"""Diagnostic: with vectors u and weights w fixed (error_2 unchanged), optimize only the identity offsets W
to minimize lambda_eff = sqrt(g (2 Lambda - g)) subject to E_gap g >= floor. Formulas as tools/chem_lambda_anatomy.py."""
import sys, numpy as np, torch
torch.set_default_dtype(torch.float64)
d = '/home/sajid/Work/google_quantum_ai/work/chem/public'
st = np.load(d + '/state.npz'); oei = np.load(d + '/../ref_oei.npy'); tei = np.load(d + '/../ref_tei_f32.npy').astype(np.float64)
w, W0, S, beta1 = st['w'], st['W'], st['S'], float(st['beta_1'])
ecore, eta, Eup = float(st['ecore']), int(st['electrons']), float(st['energy_upper'])
R, B, C = w.shape; N = oei.shape[0]
u = st['vectors'][N:].reshape(R, B, N); u = u / np.linalg.norm(u, axis=2, keepdims=True)
X = np.einsum('rbp,rbq,rbc->rcpq', u, u, w); X = np.tril(X) + np.swapaxes(np.tril(X, -1), -1, -2)
h1_thc = oei - 0.5 * np.einsum('prrq->pq', tei)
H0 = torch.tensor(h1_thc - 0.5 * eta * S + beta1 * np.eye(N)); Xt = torch.tensor(X)
l1w = torch.tensor(np.abs(w).sum(1)); sw = torch.tensor(w.sum(1))
base = Eup - ecore + eta * beta1; G0 = 3.914898
def parts(Wt):
    h = H0 - torch.einsum('rc,rcpq->pq', Wt, Xt); h = 0.5 * (h + h.T)
    ev = torch.linalg.eigvalsh(h)
    lam1 = ev.abs().sum(); neg = -ev.clamp(max=0).sum()
    lam2 = 0.25 * ((l1w + (Wt + sw).abs()) ** 2).sum()
    g = base + 2 * neg + 0.5 * (Wt ** 2).sum()
    return lam1 + lam2, g, ev
def leff(Wt):
    L, g, _ = parts(Wt); return torch.sqrt(g * (2 * L - g)), g
Wt = torch.tensor(W0.copy(), requires_grad=True)
with torch.no_grad(): l0, g0 = leff(Wt)
print(f'start lambda_eff {l0.item():.6f} gap {g0.item():.6f}')
best = (l0.item(), W0.copy())
for mu in [1e2, 1e3, 1e4, 1e5]:
    opt = torch.optim.LBFGS([Wt], lr=0.5, max_iter=400, history_size=50, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad(); l, g = leff(Wt); loss = l + mu * torch.relu(G0 - g) ** 2; loss.backward(); return loss
    for _ in range(5): opt.step(closure)
    with torch.no_grad():
        l, g = leff(Wt)
        # repair: scale feasibility by bisection toward start if gap below floor
        print(f'mu {mu:g}: lambda_eff {l.item():.6f} gap {g.item():.6f} feasible {g.item() >= G0}')
        if g.item() >= G0 and l.item() < best[0]: best = (l.item(), Wt.detach().numpy().copy())
L, g, ev = parts(torch.tensor(best[1]))
print(f'BEST feasible lambda_eff {best[0]:.6f} (start {l0.item():.6f}); rel change {best[0]/l0.item()-1:+.5%}; '
      f'positive h1p eig sum {ev.clamp(min=0).sum().item():.4f}')
np.save('/home/sajid/Work/google_quantum_ai/work/lamW/W_best.npy', best[1])
