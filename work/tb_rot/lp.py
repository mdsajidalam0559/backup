"""Re-solve the 33 invsqrt rotation angles to maximize the verifier's min_margin = min_x (tol(x) - |error(x)|).

error(x) = e0(x) + sum_j d_j * B[x, j]  (exact: the phase is linear in the rotation angles; units 2^-64 turns).
Cutting plane: solve the LP on the currently tightest inputs, check all inputs exactly in integers, add violators,
repeat. Output: lp_result.npz with integer deltas d (2^-64 turns) and the new exact min_margin.
"""
import sys
from fractions import Fraction as F

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/data/verifiers')
from invsqrt import verify_submission_invsqrt as V  # noqa: E402

W = '/home/sajid/Work/google_quantum_ai/work/tb_rot'
parts = [np.load(f'{W}/full_{i}.npz') for i in range(4)]
B = np.concatenate([p['B'] for p in parts])
ph = np.concatenate([p['phase'] for p in parts])
angles = [F(str(s)) for s in parts[0]['angles']]
del parts
spec = V.ProblemSpecInvSqrt.for_n_p(V.N_P)
xs = np.arange(1, spec.max_x + 1, dtype=np.uint64)
assert len(ph) == len(xs)
tgt, tol = V.reference_values(spec, xs)
e0 = (ph - tgt).view(np.int64)
tol_i = tol.astype(np.int64)
del xs, tgt, ph
n = B.shape[1]


def margins(d):
    e = e0.copy()
    for j in range(n):
        if d[j]:
            e += B[:, j].astype(np.int64) * int(d[j])
    return tol_i - np.abs(e)


m_base = margins(np.zeros(n, dtype=np.int64))
m0 = int(m_base.min())
print('base min_margin', m0, flush=True)

S = 1e-6
active = np.argsort(m_base)[:20000]
d = np.zeros(n, dtype=np.int64)
for it in range(40):
    Pa = B[active].astype(np.float64)
    up = (tol_i[active] - e0[active]) * S
    lo = (-tol_i[active] - e0[active]) * S
    A = np.vstack([np.hstack([Pa, np.ones((len(Pa), 1))]), np.hstack([-Pa, np.ones((len(Pa), 1))])])
    b = np.concatenate([up, -lo])
    c = np.zeros(n + 1); c[-1] = -1
    res = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * (n + 1), method='highs')
    if res.status != 0:
        print('LP status', res.status, res.message); break
    t_lp = res.x[-1] / S
    d = np.round(res.x[:n] / S).astype(np.int64)
    m = margins(d)
    m_true = int(m.min())
    viol = np.flatnonzero(m < t_lp - 1.0)
    print(f'iter {it}: active {len(active)}  LP t {t_lp:.6e}  true min {m_true:.6e}  violators {len(viol)}', flush=True)
    if len(viol) == 0:
        break
    add = viol[np.argsort(m[viol])[:20000]]
    active = np.unique(np.concatenate([active, add]))

m1 = int(margins(d).min())
eps0 = np.pi * m0 / 2**64 / 33
eps1 = np.pi * m1 / 2**64 / 33
gT = 33 * 0.56 * np.log2(eps1 / eps0)
print('RESULT base', m0, 'new', m1, 'ratio', m1 / m0, 'eps0', eps0, 'eps1', eps1,
      'T saved', gT, 'Toffoli-eq saved', gT / 4, flush=True)
new_angles = [a + F(int(di), 2**63) for a, di in zip(angles, d)]   # half turns (1 unit = 2^-64 turn = 2^-63 half turn)
np.savez(f'{W}/lp_result.npz', d=d, m0=m0, m1=m1,
         new=np.array([str(x) for x in new_angles]), old=np.array([str(x) for x in angles]))
