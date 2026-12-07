"""own/model.py -- integer model of our invsqrt chain (own code; the root/centre/series/feed structure follows
ThemBones' FC family-C design, Apache-2.0, see ../fc/NOTICE).

Chain (all x = 1..3,133,452):
  NORM   n = x 4^k in [2^20, 2^22)
  ROOT   Q = isqrt(n >> 2(10-m))  (m+1 bits, Q in [2^m, 2^(m+1))), d = 2Q + 1 (m+2 bits), v = Q - 2^m (m wires)
  CENTRE delta = n - 4^(9-m) d^2,  u = delta / (4^(9-m) d^2)
  SERIES S(u) = sum_{j<=J} binom(-1/2, j) u^j            (ideal here; circuit-level recurrences come later)
  FEED   N = 2^(K') + 2^(m+1) U,  U = round((2^K' (S-1)) / 2^(m+1))   with 2^K' / d ~ Y (w-bit word)
  MAIN   Y = round(N / d)  (mode 'round')  or floor (mode 'floor')
  PHASE  phase = Y * 2^(k - Kw) turns  (Kw = w + 10, so Y ~ 2^(w+10)/sqrt(n) in (2^(w-1), 2^w])
Reports max |err|/tol, min margin, rotation Toff-eq (33 rotations, best constant offset), MAIN width estimate
m + (m+3) + feed bits. usage: model.py m w J [mode]
"""
import math, sys
import numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/data/verifiers')
from invsqrt import verify_submission_invsqrt as V

MAXX = 3133452
_spec = V.ProblemSpecInvSqrt.for_n_p(V.N_P)
_x = np.arange(1, MAXX + 1, dtype=np.uint64)
TGT, TOL = V.reference_values(_spec, _x)
TOLI = TOL.astype(np.int64)


def norm(x):
    lead = np.floor(np.log2(x.astype(np.float64))).astype(np.int64)
    lead = np.where((1 << (lead + 1)) <= x, lead + 1, lead)
    lead = np.where((1 << lead) > x, lead - 1, lead)
    k = (21 - lead) // 2
    return x << (2 * k), k


def isqrt_np(a):
    r = np.floor(np.sqrt(a.astype(np.float64))).astype(np.int64)
    r = np.where(r * r > a, r - 1, r)
    return np.where((r + 1) * (r + 1) <= a, r + 1, r)


def report(tag, Y, k, w):
    sh = 64 - (w + 10) + k                               # Y * 2^(k-w-10) turns -> 2^-64 units
    assert sh.min() >= 0
    ph = (Y.astype(np.uint64) << sh.astype(np.uint64))
    err = (ph - TGT).view(np.int64)
    t = (int((err + TOLI).min()) - int((err - TOLI).max())) // 2      # best constant offset margin
    m0 = int((TOLI - np.abs(err)).min())
    def rot(mm):
        if mm <= 0: return float('nan')
        eps = math.pi * mm / 2**64 / 33
        return 33 * (0.56 * math.log2(1 / eps) + 5.3) / 4
    r = np.abs(err) / TOL.astype(np.float64)
    print(f'{tag}: max|err|/tol {r.max():.3f}  margin {m0:>11d} offset-opt {t:>11d}  rotTofEq {rot(t):7.2f}', flush=True)
    return t


def chain(m, w, J, mode='round'):
    x = np.arange(1, MAXX + 1, dtype=np.int64)
    n, k = norm(x)
    Q = isqrt_np(n >> (2 * (10 - m)))
    d = 2 * Q + 1
    delta = n - (4 ** (9 - m)) * d * d
    u = delta.astype(np.float64) / ((4.0 ** (9 - m)) * d.astype(np.float64) ** 2)
    S1 = np.zeros_like(u)                                 # S - 1
    for j in range(1, J + 1):
        S1 += math.comb(2 * j, j) * (-0.25) ** j * u ** j     # binom(-1/2, j) = (-1/4)^j C(2j, j)
    Kp = w + 10 - (9 - m)                                 # 2^Kp / d = 2^(w+10) / (2^(9-m) d) ~ Y
    U = np.round(S1 * 2.0 ** (Kp - (m + 1))).astype(np.int64)
    N = (np.int64(1) << Kp) + (U << (m + 1))
    Y = N // d if mode == 'floor' else (2 * N + d) // (2 * d)
    feed = int(np.ceil(np.log2(np.abs(U).max() + 1))) + 1
    return Y, k, feed, U, d, delta


if __name__ == '__main__':
    m, w, J = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    mode = sys.argv[4] if len(sys.argv) > 4 else 'round'
    Y, k, feed, U, d, delta = chain(m, w, J, mode)
    report(f'm={m} w={w} J={J} {mode} feed={feed} MAINwidth~{m + (m + 3) + feed}', Y, k, w)
