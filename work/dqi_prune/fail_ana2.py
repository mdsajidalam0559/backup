import numpy as np, sys
from fail_ana import *
def bm(seq):
    C = [1]; B = [1]; L = 0; m = 1; b = 1; disc = []; Ls = []
    for n in range(len(seq)):
        d = seq[n]
        for i in range(1, L + 1): d ^= mul(C[i] if i < len(C) else 0, seq[n - i])
        disc.append(d)
        if d != 0:
            T = C[:]; coef = mul(d, inv(b)); Bs = [0] * m + B
            C = C + [0] * max(0, len(Bs) - len(C))
            for i, bb in enumerate(Bs): C[i] ^= mul(coef, bb)
            if 2 * L <= n: L = n + 1 - L; B = T; b = d; m = 1
            else: m += 1
        else: m += 1
        Ls.append(L)
    return disc, Ls
def deg(p):
    for i in range(len(p) - 1, -1, -1):
        if p[i]: return i
    return -1
def pdivmod(a, b):
    a = a[:]; db = deg(b); q = [0] * max(1, len(a))
    ib = inv(b[db])
    while deg(a) >= db:
        da = deg(a); c = mul(a[da], ib); q[da - db] ^= c
        for i in range(db + 1): a[da - db + i] ^= mul(c, b[i])
    return q, a
def euclid(syn, t=35):
    r0 = [0] * 70 + [1]; r1 = syn[:] + [0]
    drops = []; steps = 0
    while deg(r1) >= t:
        q, r = pdivmod(r0, r1)
        drops.append(deg(r1) - deg(r))
        r0, r1 = r1, r; steps += 1
    return drops
if __name__ == '__main__':
    shots = [tuple(map(int, a.split(':'))) for a in sys.argv[2:]]
    for bt, s in shots:
        k, pos, val = shot(sys.argv[1], bt, s)
        r = analyze(k, pos, val); syn = r['syn']
        dr, _ = bm(syn[::-1])
        z_rev = [n for n, d in enumerate(dr) if d == 0]
        ed = euclid(syn)
        print(f'{bt}:{s} k={k} revBM zero-disc steps {z_rev[:12]} ; euclid degree drops != 1: {[ (i,d) for i,d in enumerate(ed) if d != 1]} nsteps {len(ed)}')
