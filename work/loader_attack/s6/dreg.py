"""semi-regular degree of regularity over GF(2) (with field equations): first D where the coefficient of
(1+z)^n / prod_i (1+z^{d_i}) is <= 0.  Complexity estimate ~ C(n, D)^omega (omega=2, sparse linear algebra)."""
import math, sys
def dreg(n, degs, Dmax=3000):
    # series coefficients up to Dmax: start with (1+z)^n, divide by (1+z^d) for each eq
    from collections import Counter
    c = [math.comb(n, k) for k in range(Dmax + 1)]
    for d, cnt in Counter(degs).items():
        for _ in range(cnt):
            for k in range(d, Dmax + 1): c[k] -= c[k - d]   # divide by (1+z^d): a_k = c_k - a_{k-d}
    for k in range(Dmax + 1):
        if c[k] <= 0: return k
    return None
def report(name, n, degs):
    D = dreg(n, degs)
    if D is None: print(name, 'n', n, 'm', len(degs), 'Dreg > 3000'); return
    print(name, 'n', n, 'm', len(degs), 'Dreg', D, 'log2 C(n,D)^2 = %.0f' % (2 * math.log2(math.comb(n, D))))
for name, n, degs in [
    ('toy (8,4,20) N=13 trilinear X,s,y', 6*6 + 13*(8+8), [3]*(2*6*13)),
    ('k1 N=95 trilinear (X,s,y), 400 vars fixed', 780 + 95*44 - 400, [3]*3800),
    ('k1 N=95 planes guessed: bilinear (X,s)', 780 + 95*30, [2]*3800),
]:
    report(name, n, degs)
