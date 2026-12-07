"""Tolerance budget of IDEAL phase words (measured, exact integers, all x).

Model: n = x*4^k normalized to [2^20,2^22); Y = rounding of 2^(m+10)/sqrt(n) to an m-significant-bit integer
(round-to-nearest or floor); phase = Y * 2^(k-(m+10)) turns, then bits below 2^-L turns dropped (floor) or rounded,
mod 1. Reports min_margin (units 2^-64 turn), max err/tol, eps and rotation Toffoli-eq for 33 rotations, with the best
constant offset (a free global phase = what the LP can always do).
"""
import math, sys
import numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/data/verifiers')
from invsqrt import verify_submission_invsqrt as V

spec = V.ProblemSpecInvSqrt.for_n_p(V.N_P)
xs = np.arange(1, spec.max_x + 1, dtype=np.uint64)
tgt, tol = V.reference_values(spec, xs)
tgt = tgt.astype(object) if False else tgt
tol_i = tol.astype(np.int64)
x = np.arange(1, spec.max_x + 1, dtype=np.int64)
lead = np.floor(np.log2(x)).astype(np.int64)
# fix float log2 at powers of two
lead = np.where((1 << (lead + 1)) <= x, lead + 1, lead); lead = np.where((1 << lead) > x, lead - 1, lead)
k = (21 - lead) // 2
n = x << (2 * k)
assert n.min() >= 1 << 20 and n.max() < 1 << 22
# exact 2^64/sqrt(x)-scale reference in float128-free way: use python ints once
import math as M
def ideal_word(m, mode):
    # Y = 2^(m+10)/sqrt(n): compute floor(2^(2m+20+2G)/n) isqrt, G guard bits, then round
    G = 4
    num = 1 << (2 * (m + 10 + G))
    Yg = np.array([M.isqrt(num // int(v)) for v in n.tolist()], dtype=object)
    if mode == 'near':
        Y = [(int(y) + (1 << (G - 1))) >> G for y in Yg]
    else:
        Y = [int(y) >> G for y in Yg]
    return np.array(Y, dtype=object)

def phase_units(Y, m, L, lowmode):
    # phase in 2^-64 units: Y * 2^(k - (m+10)) turns, truncated to 2^-L
    out = np.empty(len(Y), dtype=np.uint64)
    MASK = (1 << 64) - 1
    for i, (y, kk) in enumerate(zip(Y.tolist(), k.tolist())):
        e = m + 10 - kk  # Y * 2^-e turns
        if e > L:
            sh = e - L
            yy = (y + (1 << (sh - 1))) >> sh if lowmode == 'near' else y >> sh
            v = (yy << (64 - L)) & MASK
        else:
            v = (y << (64 - e)) & MASK
        out[i] = v
    return out

def report(tag, ph):
    err = (ph - tgt).view(np.int64)
    # best constant offset c minimizing max(|err - c| - tol): solve by bisection on margin
    lo, hi = err - tol_i, err + tol_i   # need lo <= c <= hi... margin t: c in [err - tol + t, err + tol - t]
    # maximize t: t* = (min(hi) - max(lo))/2, c = (min(hi)+max(lo))/2
    t = (int(hi.min()) - int(lo.max())) // 2
    t0 = int((tol_i - np.abs(err)).min())
    nrot = 33
    def rotq(mm):
        if mm <= 0: return float('nan')
        eps = math.pi * mm / 2**64 / nrot
        return nrot * (0.56 * math.log2(1 / eps) + 5.3) / 4
    print(f'{tag}: margin {t0:>12d} (offset-opt {t:>12d})  rotTofEq {rotq(t0):7.2f} / {rotq(t):7.2f}  '
          f'max err/tol {float(np.max(np.abs(err)/tol)):.3f}', flush=True)

if __name__ == '__main__':
    for m in [int(a) for a in sys.argv[1:]] or [25, 26, 27]:
        for mode in ['near', 'floor']:
            Y = ideal_word(m, mode)
            for L, lm in [(36, 'floor'), (36, 'near'), (37, 'near')]:
                report(f'm={m} Y{mode:5s} L={L} low{lm:5s}', phase_units(Y, m, L, lm))
