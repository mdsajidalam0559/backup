import sys
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
import rlib
import tcost
from rlib import N

torch.set_num_threads(6)
ctx = rlib.Ctx(need_ref=False)
z = np.load(sys.argv[1]); U = z['U']; w = z['W']; R, B, C = w.shape; A = N + R * B
U2 = U.reshape(-1, N); U2 = U2 / np.linalg.norm(U2, axis=1, keepdims=True)
m = rlib.TorchModel(ctx, R, B, C)
th = rlib.gauge_fix(rlib.angles_from_vectors(U2, ctx.edges), ctx.tree, rlib.helper_target(A)[N:])
h = tcost.all_h(m, th, w)
np.save(sys.argv[2], h)
cl = tcost.cost_by_l(ctx, U2, h)
np.save(sys.argv[2].replace('.npy', '_cl.npy'), cl)
lid = (N + np.arange(R * B)) & 15
ident = cl[np.arange(R * B), lid].sum()
best = cl.min(1).sum()
plain = tcost.plain_cost(th * 128, h).sum()
tot = 0
for r in range(R):
    rows = np.arange(r * B, (r + 1) * B); slots = lid[rows]
    M = cl[rows][:, slots]; i, j = linear_sum_assignment(M); tot += M[i, j].sum()
e0 = m.err(torch.tensor(th), torch.tensor(w))
f = lambda c: np.sqrt(e0 ** 2 + c) * 1e3
print(f'est. rounding cost (E2): plain(no T) {plain:.3e} [{f(plain):.1f}]  T identity {ident:.3e} [{f(ident):.1f}]  '
      f'T assigned {tot:.3e} [{f(tot):.1f}]  best-l bound {best:.3e} [{f(best):.1f}]')
