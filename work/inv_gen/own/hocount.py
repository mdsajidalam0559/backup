"""Count the signed-digit monomials of the HO polynomial U = 2^E * sum_j a_j (P/2^F)^j, P = sum_{i<D} s_i 2^i,
s_i = +-1, kept if |coef| >= 2^-g (U units). Each kept monomial of degree >= 2 is one XOR-set bit per 1-bit of its
coefficient above 2^-g; reports bits per column and the max column height (~ adder layers)."""
import sys, math
from fractions import Fraction as Fr
from collections import defaultdict
D, F, E, J, g = [int(a) for a in sys.argv[1:6]]
a = {j: Fr(math.comb(2 * j, j)) * Fr(-1, 4) ** j for j in range(1, J + 1)}
thr = Fr(1, 2 ** g)
poly = {frozenset(): Fr(1)}            # P^0
tot = defaultdict(Fr)
cap = Fr(1, 2 ** (g + 8))             # prune intermediate terms far below threshold
for j in range(1, J + 1):
    new = defaultdict(Fr)
    for S, c in poly.items():
        for i in range(D):
            T = S ^ {i}
            new[frozenset(T)] += c * 2 ** i
    scale = a[j] * Fr(2) ** E / Fr(2) ** (F * j)
    poly = {}
    for S, c in new.items():
        if abs(c * Fr(2) ** E / Fr(2) ** (F * j)) * max(1, abs(a.get(j + 1, 1)) * 2 ** D / Fr(2) ** F) * 4 >= cap or len(S) <= 1:
            poly[S] = c
    for S, c in poly.items():
        tot[S] += a[j] * c * Fr(2) ** E / Fr(2) ** (F * j)
cols = defaultdict(int); nmon = defaultdict(int)
for S, c in tot.items():
    if len(S) < 2 or abs(c) < thr: continue
    nmon[len(S)] += 1
    v = abs(c); e = 0
    # binary expansion bits at weights 2^e for e >= -g
    q = int(v * 2 ** g)
    while q:
        if q & 1: cols[e - g] += 1
        q >>= 1; e += 1
print('kept monomials by degree:', dict(nmon), ' total bits', sum(cols.values()), ' max column height', max(cols.values()) if cols else 0)
print('column heights (weight: count):', dict(sorted(cols.items())))
