"""e2-only alternating exact block solves: group r <- best rank-C PSD approximation given the others (closed form via eigh in the K_rr metric).
als.py MODE SEED SWEEPS   MODE: cur | rand | zero | pert:<s>"""
import sys, time, numpy as np
z = np.load('fast_cache.npz'); K = z['K']; Nr = z['Nr']; M2 = float(z['M2']); w0 = z['w0']; R, B, C = w0.shape
mode, seed, sweeps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(seed)
Kb = K.reshape(R, B, R, B).transpose(0, 2, 1, 3)      # (R,R,B,B)
L = np.stack([np.linalg.cholesky(Kb[r, r]) for r in range(R)])
Li = np.stack([np.linalg.inv(L[r]) for r in range(R)])
Tm = np.stack([Li[r] @ Nr[r] @ Li[r].T for r in range(R)])
Crs = np.einsum('rab,rsbc->rsac', Li, Kb)             # C_rs = L_r^{-1} K_rs
def e2sq(G):
    t = M2 - 2 * np.einsum('rab,rab->', G, Nr)
    KG = np.einsum('rsab,sbc->rsac', Kb, G)            # K_rs G_s
    t += np.einsum('rsac,srcd,rda->', KG, Kb, G) if False else sum(np.sum((KG[r, s] @ Kb[s, r]) * G[r].T) for r in range(R) for s in range(R))
    return t
if mode == 'cur': w = w0.copy()
elif mode == 'rand': w = np.abs(rng.standard_normal(w0.shape)) * w0.std() * (rng.random(w0.shape) < 0.8)
elif mode == 'randn': w = rng.standard_normal(w0.shape) * w0.std()
elif mode == 'zero': w = np.zeros_like(w0)
elif mode.startswith('pert:'): w = w0 * (1 + float(mode[5:]) * rng.standard_normal(w0.shape))
G = np.einsum('rbc,rdc->rbd', w, w)
print(mode, seed, 'start e2 = %.6f mHa' % (1e3 * np.sqrt(max(e2sq(G), 0))), flush=True)
t = time.time(); gaps = None
for sw in range(1, sweeps + 1):
    order = rng.permutation(R) if mode != 'cur' else range(R)
    for r in order:
        T = Tm[r].copy()
        for s in range(R):
            if s != r: T -= Crs[r, s] @ G[s] @ Crs[r, s].T
        T = 0.5 * (T + T.T)
        ev, V = np.linalg.eigh(T)
        idx = np.argsort(ev)[::-1][:C]; lam = np.maximum(ev[idx], 0)
        H = (V[:, idx] * lam) @ V[:, idx].T
        G[r] = Li[r].T @ H @ Li[r]
        if sw == sweeps or sw % 500 == 0:
            srt = np.sort(ev)[::-1]
            gaps = (gaps or []) + [(r, srt[C - 1], srt[C], (srt > 0).sum())]
    if sw in (1, 2, 5, 10, 20, 50, 100, 200) or sw % 500 == 0 or sw == sweeps:
        print(f'sweep {sw}: e2 = {1e3 * np.sqrt(max(e2sq(G), 0)):.6f} mHa  {time.time() - t:.0f}s', flush=True)
        if gaps: print('   eig46/eig47/#pos per group:', [(r, round(a, 5), round(b, 5), int(n)) for r, a, b, n in gaps[-R:]], flush=True); gaps = None
np.save(f'runs/als_{mode.replace(":", "")}_{seed}_G.npy', G)
