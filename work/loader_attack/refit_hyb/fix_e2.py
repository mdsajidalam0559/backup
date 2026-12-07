"""From the hybrid point, lower error_2 by L-BFGS on the weights of the two-body vectors whose words ozertuu changed
(or all w with ALL=1), stopping as soon as e2 <= 0.02 - 5e-12 Ha. Then saves state_istep.npz if all gates hold."""
import os
import sys
import numpy as np
import torch
sys.argv = ['opt.py', '0']
import opt  # noqa: E402
from opt import x0, fg_all, save, log, m, R, B, C, nw  # noqa: E402

Wo = np.load('/home/sajid/Work/google_quantum_ai/work/loader_attack/words_oz.npy')
T = np.load('/home/sajid/Work/google_quantum_ai/work/loader_attack/table_words.npy')
D = np.load('/home/sajid/Work/google_quantum_ai/work/loader_attack/dead_stage.npy')
ch = ((Wo != T) & ~D).any(axis=2)            # (15, 1219) rows touched per batch
rows = sorted(set(np.nonzero(ch.any(0))[0].tolist()))
mask = np.zeros((R, B), bool)
for r in rows:
    if r >= 76:
        mask[divmod(r - 76, B)] = True
if os.environ.get('ALL') == '1':
    mask[:] = True
log(f'fix_e2: {mask.sum()} vectors free')
w0 = torch.tensor(m.w0)
W0 = torch.tensor(m.W0)
sel = torch.tensor(np.repeat(mask[:, :, None], C, axis=2))
T2 = (0.02 - 5e-12) ** 2


def e2sq(dw):
    w = w0 + dw * sel
    F = torch.einsum('rbp,rbc->prc', m.A, w).reshape(m.A.shape[2], -1)
    Rk = F @ F.T - m.M
    return (Rk * Rk).sum()


dw = torch.zeros_like(w0, requires_grad=True)
optim = torch.optim.LBFGS([dw], lr=1, max_iter=20, history_size=30, line_search_fn='strong_wolfe')
for it in range(200):
    def closure():
        optim.zero_grad()
        v = e2sq(dw)
        v.backward()
        return v
    optim.step(closure)
    with torch.no_grad():
        v = e2sq(dw).item()
    log(f'fix_e2 it {it}: e2={np.sqrt(v):.12f} |dw|={dw.norm().item():.3e}')
    if v <= T2:
        break
# back-track along the segment to the first point under target (smallest change)
with torch.no_grad():
    lo, hi = 0.0, 1.0
    d = dw.detach().clone()
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if e2sq(mid * d).item() <= T2:
            hi = mid
        else:
            lo = mid
    w = (w0 + hi * d * sel).numpy()
# rebuild x in opt's (wp, wn, bp, bn) parametrisation, keeping w_B = W + sum_b w (so W unchanged)
wB = m.W0 + w.sum(1)
x = np.concatenate([np.maximum(w, 0).ravel(), np.maximum(-w, 0).ravel(), np.maximum(wB, 0).ravel(),
                    np.maximum(-wB, 0).ravel()])
f, g, _ = fg_all(x)
log(f'fix_e2 done: t={hi:.4f} f={f:.12f} g={g}')
save(x, 'fixe2')
