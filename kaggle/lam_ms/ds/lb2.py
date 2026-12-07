"""Long L-BFGS-B on the AL with the high-precision recentred model (fast2). lb2.py TAG init CHUNKS ITERS_PER_CHUNK [maxcor]"""
import os, sys, time, numpy as np, torch
from scipy.optimize import minimize
import alp
from alp import FM, pack, unpack_np, evalx, Y0
tag = sys.argv[1]; os.makedirs('runs', exist_ok=True); lf = open(f'runs/{tag}.log', 'a')
def log(s):
    print(s, flush=True); lf.write(s + '\n'); lf.flush()
y = Y0.copy(); mu = np.full(3, float(os.environ.get('MU', '1e4')))
if sys.argv[2] != '-':
    st = np.load(sys.argv[2]); x = pack(st['w'], st['H2_I'])
    if 'y' in st.files and os.environ.get('WARM', '1') == '1': y = st['y']
else:
    x = pack(FM.w0, FM.W0 + FM.w0.sum(1))
CH = int(sys.argv[3]); IT = int(sys.argv[4]); MC = int(sys.argv[5]) if len(sys.argv) > 5 else 50
UPD = int(os.environ.get('UPD', '1'))
t0 = time.time()
for ch in range(CH):
    yt, mut = torch.tensor(y), torch.tensor(mu)
    def fun(xv):
        xt = torch.tensor(xv, requires_grad=True); f, g = evalx(xt)
        L = f + (0.5 * mut * torch.clamp(g + yt / mut, min=0) ** 2 - yt ** 2 / (2 * mut)).sum()
        if not torch.isfinite(L): return 1e10, np.zeros_like(xv)
        gr, = torch.autograd.grad(L, xt); return L.item(), gr.numpy()
    res = minimize(fun, x, jac=True, method='L-BFGS-B', bounds=[(0, None)] * len(x), options=dict(maxiter=IT, maxcor=MC, ftol=0, gtol=0, maxfun=IT * 2, maxls=40))
    x = res.x
    with torch.no_grad(): f, g = evalx(torch.tensor(x))
    g = g.numpy(); est = f.item() + float(y @ g)
    log(f'{tag} chunk {ch}: Phi={res.fun:.12f} f={f.item():.10f} est={est:.10f} g={np.array2string(g, precision=2)} nit={res.nit} nz={int((x[:alp.nw] - x[alp.nw:2 * alp.nw] != 0).sum())} {time.time() - t0:.0f}s {res.message if res.nit < IT else ""}')
    if UPD and (ch + 1) % UPD == 0: y = np.maximum(0, y + mu * g)
    w, wB = unpack_np(x); np.savez(f'runs/{tag}_state.npz', w=w, H2_I=wB, y=y, mu=mu)
    if time.time() - t0 > float(os.environ.get('SECONDS', '1e9')): break
