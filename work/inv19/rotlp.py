#!/usr/bin/env python3
"""rotlp.py -- rotation-angle LP on a sample of x (local, light).

phase(x) = c(x) + sum_j a_j b_j(x); maximize min_x tol(x) - |err(x)| over angle deltas d_j (units 2^-64 turn).
usage: rotlp.py CIRCUIT.kmx [nsample] [--drop j]   (--drop j: force rotation j to angle 0, i.e. remove it)
"""
import sys
import numpy as np
from scipy.optimize import linprog
from sim75 import parse, Sim, sample_x, margins, half_turns_to_units, MASK64
from fractions import Fraction


def zclass(a):
    if a % Fraction(1, 2) == 0:
        return 'clifford'
    if a % Fraction(1, 4) == 0:
        return 't'
    return 'rotation'


def extract(ops, xs, mode='rand', seed=1):
    rot = [i for i, op in enumerate(ops) if op[0] == 'Z_POW' and zclass(op[4]) == 'rotation']
    B = np.zeros((len(xs), len(rot)), np.uint8)
    idx = {i: k for k, i in enumerate(rot)}
    s = Sim(xs, 36, mode, seed)

    def hook(i, sm):
        k = idx.get(i)
        if k is not None:
            op = ops[i]
            m = sm.stack[-1] if op[3] is None else sm.stack[-1] & sm.bit(op[3])
            B[:, k] = sm.unpack(sm.S[op[1][0]] & m)
    s.run(ops, hook=hook)
    return rot, B, s.phase()


def solve(xs, B, ph, fixed=None, it_max=30, verbose=True):
    n = B.shape[1]
    m0, e0 = margins(xs, ph)
    tol = (m0 + np.abs(e0)).astype(np.int64)
    fixed = fixed or {}
    e0 = e0.copy()
    for j, v in fixed.items():
        e0 += B[:, j].astype(np.int64) * int(v)
    free = [j for j in range(n) if j not in fixed]
    Bf = B[:, free].astype(np.float64)
    S = 1e-6
    mm = tol - np.abs(e0)
    active = np.argsort(mm)[:5000]
    d = np.zeros(n, np.int64)
    for j, v in fixed.items():
        d[j] = v
    for it in range(it_max):
        P = Bf[active]
        A = np.vstack([np.hstack([P, np.ones((len(P), 1))]), np.hstack([-P, np.ones((len(P), 1))])])
        b = np.concatenate([(tol[active] - e0[active]) * S, (tol[active] + e0[active]) * S])
        c = np.zeros(len(free) + 1); c[-1] = -1
        res = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * (len(free) + 1), method='highs')
        if res.status != 0:
            print('LP fail', res.message); return None, None
        t = res.x[-1] / S
        df = np.round(res.x[:-1] / S).astype(np.int64)
        e = e0 + (B[:, free].astype(np.int64) * df).sum(1)
        m = tol - np.abs(e)
        viol = np.flatnonzero(m < t - 4)
        if verbose:
            print(f' it {it} active {len(active)} LP {t:.6e} exact {m.min():.6e} viol {len(viol)}', flush=True)
        if len(viol) == 0:
            break
        active = np.unique(np.concatenate([active, viol[np.argsort(m[viol])[:5000]]]))
    d[free] = df
    return d, int(m.min())


if __name__ == '__main__':
    h, ops = parse(sys.argv[1])
    ns = int(sys.argv[2]) if len(sys.argv) > 2 else 1 << 16
    xs = sample_x(ns)
    rot, B, ph = extract(ops, xs)
    rot2, B2, ph2 = extract(ops, xs, 'rand', 7)
    print('rotations', len(rot), 'B deterministic across seeds:', np.array_equal(B, B2), 'phase same:',
          np.array_equal(ph, ph2))
    m0, e0 = margins(xs, ph)
    print('base min margin', m0.min(), 'at x', xs[np.argmin(m0)])
    print('fire freq', np.round(B.mean(0), 3))
    d, m1 = solve(xs, B, ph)
    print('LP min margin', m1, 'ratio', m1 / m0.min(), 'T saved', 33 * 0.56 * np.log2(m1 / m0.min()))
    print('d', d.tolist())
    np.savez('rotlp_sample.npz', xs=xs, B=B, ph=ph, d=d, rot=rot)
