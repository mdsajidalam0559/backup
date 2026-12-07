"""lpdrop.py -- LP margin with some rotations removed (angle set to 0), re-solving the rest.
usage: lpdrop.py j1,j2,...   (empty string = none)"""
import sys
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/data/verifiers')
from invsqrt import verify_submission_invsqrt as V
W = '/home/sajid/Work/google_quantum_ai/work/rot37'
parts = [np.load(f'{W}/full_{i}.npz') for i in range(4)]
B = np.concatenate([p['B'] for p in parts]); ph = np.concatenate([p['phase'] for p in parts])
angles = [F(str(s)) for s in parts[0]['angles']]; del parts
spec = V.ProblemSpecInvSqrt.for_n_p(V.N_P)
xs = np.arange(1, spec.max_x + 1, dtype=np.uint64)
tgt, tol = V.reference_values(spec, xs)
e0 = (ph - tgt).view(np.int64); tol_i = tol.astype(np.int64); del xs, tgt, ph
M64 = 1 << 64
def units(a):  # half-turns -> signed units of 2^-64 turn
    u = int(a * 2**63) % M64
    return u - M64 if u >= M64 // 2 else u
drop = [int(t) for t in sys.argv[1].split(',') if t != '']
for j in drop:
    e0 = e0 - B[:, j].astype(np.int64) * units(angles[j])
keep = [j for j in range(B.shape[1]) if j not in drop]
B = B[:, keep]; n = B.shape[1]
# constant offset is free (global phase via Z on... allow it as a free column of ones)
def margins(d, c0):
    e = e0 + int(c0)
    for j in range(n):
        if d[j]: e = e + B[:, j].astype(np.int64) * int(d[j])
    return tol_i - np.abs(e)
m_base = margins(np.zeros(n, np.int64), 0)
print('drop', drop, 'start min margin', int(m_base.min()), flush=True)
S = 1e-6; active = np.argsort(m_base)[:20000]
for it in range(40):
    Pa = np.hstack([B[active].astype(np.float64), np.ones((len(active), 1))])
    up = (tol_i[active] - e0[active]) * S; lo = (-tol_i[active] - e0[active]) * S
    A = np.vstack([np.hstack([Pa, np.ones((len(Pa), 1))]), np.hstack([-Pa, np.ones((len(Pa), 1))])])
    b = np.concatenate([up, -lo]); c = np.zeros(n + 2); c[-1] = -1
    res = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * (n + 2), method='highs')
    if res.status != 0: print('LP status', res.status); break
    t_lp = res.x[-1] / S; d = np.round(res.x[:n] / S).astype(np.int64); c0 = round(res.x[n] / S)
    m = margins(d, c0); viol = np.flatnonzero(m < t_lp - 1.0)
    print(f'iter {it}: LP t {t_lp:.6e} true min {int(m.min()):.6e} viol {len(viol)}', flush=True)
    if len(viol) == 0: break
    active = np.unique(np.concatenate([active, viol[np.argsort(m[viol])[:20000]]]))
m1 = int(margins(d, c0).min())
if m1 > 0:
    eps1 = np.pi * m1 / 2**64 / n
    rotT = n * (0.56 * np.log2(1 / eps1) + 5.3) / 4
    print('RESULT drop', drop, 'min margin', m1, 'rot Toffoli-eq', rotT, '(base 33 rot at 36584657 = %.2f)' % (33 * (0.56 * np.log2(1 / (np.pi * 36584657 / 2**64 / 33)) + 5.3) / 4))
else:
    print('RESULT drop', drop, 'INFEASIBLE min margin', m1)
