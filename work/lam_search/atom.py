"""Rank-cap diagnostic: second-order value of adding a 47th column (v, omega) to group r at the v10 KKT point.
Lagrangian (y fixed) is quadratic in an added zero column: q(v,omega) = 1/2 [v;omega]^T H_r [v;omega].
Penalty-free cone: v>=0, omega <= -sum(v)  (then |W_new| = -omega, Lam2 gets omega^2/4)."""
import numpy as np, torch, sys
from fast import Fast, G_FLOOR
torch.set_num_threads(4)
FM = Fast(); R, B, C = FM.R, FM.B, FM.C
Y = torch.tensor([0.18156615, 5.85853724, 5.48313283])
st = sys.argv[1] if len(sys.argv) > 1 else None
if st: z = np.load(st); w0 = z['w']; W0 = z['H2_I'] - w0.sum(1)
else: w0 = FM.w0; W0 = FM.W0
w0t = torch.tensor(w0); W0t = torch.tensor(W0)
wabs0 = w0t.abs(); babs0 = (W0t + w0t.sum(1)).abs()
def lag(r, u):
    v = u[:B]; om = u[B]
    wnew = torch.zeros(R, B, 1); wnew = wnew + torch.zeros(R, B, 1).index_put((torch.tensor([r]),), v.reshape(1, B, 1).expand(1, B, 1)) if False else torch.cat([torch.zeros(r, B, 1), v.reshape(1, B, 1), torch.zeros(R - r - 1, B, 1)])
    Wnew = torch.cat([torch.zeros(r, 1), om.reshape(1, 1), torch.zeros(R - r - 1, 1)])
    w = torch.cat([w0t, wnew], 2); W = torch.cat([W0t, Wnew], 1)
    wabs = torch.cat([wabs0, wnew], 2)                       # assumes v >= 0
    babs = torch.cat([babs0, -(Wnew + wnew.sum(1))], 1)      # assumes omega + sum v <= 0
    p = FM.parts(w, W, wabs=wabs, babs=babs)
    g = torch.stack([p['e1sq'] / 4e-4 - 1, p['e2sq'] / 4e-4 - 1, G_FLOOR - p['gap']])
    return p['leff'] + (Y * g).sum()
rng = np.random.default_rng(0)
for r in range(R):
    H = torch.autograd.functional.hessian(lambda u: lag(r, u), torch.zeros(B + 1)).numpy()
    H = 0.5 * (H + H.T)
    ev, V = np.linalg.eigh(H)
    # cone-constrained minimum of u^T H u on ||u||=1 : parametrise u = (v, -(sum v) - t), v>=0, t>=0 ; projected gradient multi-start
    def cone_min(H, starts=30, iters=3000):
        best = (np.inf, None)
        T = np.zeros((B + 1, B + 1)); T[:B, :B] = np.eye(B); T[B, :B] = -1; T[B, B] = -1      # u = T p, p>=0
        Hp = T.T @ H @ T; Np = T.T @ T
        L = np.linalg.norm(Hp, 2)
        for s in range(starts):
            p = np.abs(rng.standard_normal(B + 1)) * (rng.random(B + 1) < rng.choice([0.05, 0.2, 1.0]))
            if s == 0: p = np.maximum(np.linalg.lstsq(T, V[:, 0], rcond=None)[0], 0)
            if s == 1: p = np.maximum(-np.linalg.lstsq(T, V[:, 0], rcond=None)[0], 0)
            if p.sum() == 0: p[rng.integers(B + 1)] = 1
            for _ in range(iters):
                nrm = p @ Np @ p; val = (p @ Hp @ p) / nrm
                grad = 2 * (Hp @ p - val * (Np @ p)) / nrm
                p = np.maximum(p - (0.5 / L) * grad * nrm, 0)
                if p.sum() == 0: break
            if p.sum() > 0:
                val = (p @ Hp @ p) / (p @ Np @ p)
                if val < best[0]: best = (val, T @ p / np.sqrt(p @ Np @ p))
        return best
    cm, u = cone_min(H)
    print(f'group {r}: eig(H) min {ev[0]:.4e} #neg {int((ev < 0).sum())} max {ev[-1]:.3e} | cone-min u^T H u = {cm:.4e}  (omega={u[B]:.3f}, nnz v={(u[:B] > 1e-6).sum()}, sum v={u[:B].sum():.3f})', flush=True)
    np.save(f'runs/atom_H_{r}.npy', H)
