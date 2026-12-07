#!/usr/bin/env python3
"""tswap.py -- (Kaggle) all-x LP tests that move the T/Clifford lattice between rotations:
columns = 33 rotations + every UNCONDITIONED exact-T Z_POW (here 1: op 8982).
Test A (per rotation j): the T becomes a free rotation, rotation j is pinned to a multiple of 1/2 (Clifford) -> T-1.
Test B (per rotation j): the T becomes free, j pinned to its nearest multiples of 1/4 (T) -> same counts, margin?
Test C (per rotation j): T stays, j pinned to multiples of 1/4 -> n_rot 32 (+T if odd quarter).
Reports the exact all-x margin of each LP and the net Toffoli-eq change.
"""
import os
import time
import numpy as np
from fractions import Fraction
from scipy.optimize import linprog
from sim75 import parse, Sim, MAXX, half_turns_to_units, reference
from rotlp import zclass

t0 = time.time()
h, ops = parse(os.environ.get('CIRC', 'base.kmx'))
MAXX = int(os.environ.get('NX', MAXX))
cols = [i for i, op in enumerate(ops) if op[0] == 'Z_POW' and (zclass(op[4]) == 'rotation' or
        (zclass(op[4]) == 't' and op[3] is None))]
isT = np.array([zclass(ops[i][4]) == 't' for i in cols])
nr = int((~isT).sum())
print('columns', len(cols), 'rotations', nr, 'T cols', [cols[k] for k in np.flatnonzero(isT)], flush=True)
idx = {i: k for k, i in enumerate(cols)}
xs_all = np.arange(1, MAXX + 1, dtype=np.int64)
B = np.zeros((MAXX, len(cols)), np.uint8)
ph = np.zeros(MAXX, np.uint64)
CH = 1 << 19
for lo in range(0, MAXX, CH):
    xs = xs_all[lo:lo + CH]
    s = Sim(xs, 37, 'rand', 21)
    Bc = np.zeros((len(xs), len(cols)), np.uint8)

    def hook(i, sm):
        k = idx.get(i)
        if k is not None:
            op = ops[i]
            m = sm.stack[-1] if op[3] is None else sm.stack[-1] & sm.bit(op[3])
            Bc[:, k] = sm.unpack(sm.S[op[1][0]] & m)
    s.run(ops, hook=hook)
    assert s.final_ok()[0] and not s.final_ok()[1]
    B[lo:lo + len(xs)] = Bc
    ph[lo:lo + len(xs)] = s.phase()
print('extracted %.0fs' % (time.time() - t0), flush=True)
tg, tol = reference(xs_all)
e0 = (ph - tg).view(np.int64)
tol = tol.astype(np.int64)
m0 = int((tol - np.abs(e0)).min())
print('base margin', m0, flush=True)
Tcol = int(np.flatnonzero(isT)[0])


def lp(free, fixed, it_max=40):
    e = e0.copy()
    for j, v in fixed.items():
        e += B[:, j].astype(np.int64) * int(v)
    free = list(free)
    Bf = B[:, free]
    S = 1e-6
    active = np.argsort(tol - np.abs(e))[:30000]
    m = None
    for it in range(it_max):
        P = Bf[active].astype(np.float64)
        A = np.vstack([np.hstack([P, np.ones((len(P), 1))]), np.hstack([-P, np.ones((len(P), 1))])])
        b = np.concatenate([(tol[active] - e[active]) * S, (tol[active] + e[active]) * S])
        c = np.zeros(len(free) + 1); c[-1] = -1
        res = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * (len(free) + 1), method='highs')
        if res.status != 0:
            return None
        t = res.x[-1] / S
        if t < 0:
            return int(t)  # LP itself infeasible (negative optimum) on the active set: certified
        df = np.round(res.x[:-1] / S).astype(np.int64)
        ee = e + (Bf.astype(np.int64) * df).sum(1) if len(free) < 40 else None
        m = tol - np.abs(ee)
        viol = np.flatnonzero(m < t - 4)
        if len(viol) == 0:
            break
        active = np.unique(np.concatenate([active, viol[np.argsort(m[viol])[:30000]]]))
    return int(m.min())


def rcost(m, n):
    eps = np.pi * m / 2 ** 64 / n
    return n * (0.56 * np.log2(1 / eps) + 5.3)


base = rcost(m0, nr)
rot_cols = [k for k in range(len(cols)) if not isT[k]]


def shift(a, c):
    dj = (half_turns_to_units(c) - half_turns_to_units(a)) & ((1 << 64) - 1)
    return dj - (1 << 64) if dj >= 1 << 63 else dj


for j in rot_cols:
    a = ops[cols[j]][4]
    for test, step, tfree in (('A', Fraction(1, 2), True), ('B', Fraction(1, 4), True), ('C', Fraction(1, 4), False)):
        q = a / step
        for c in {step * int(np.floor(float(q))), step * int(np.ceil(float(q)))}:
            if test == 'B' and zclass(c) != 't':
                continue
            if test == 'C' and False:
                continue
            free = [k for k in rot_cols if k != j] + ([Tcol] if tfree else [])
            fixed = {j: shift(a, c)}
            if not tfree:
                pass
            m = lp(free, fixed)
            if m is None or m <= 0:
                print(f'{test} rot {j} (op {cols[j]}) -> {c}: infeasible ({m})', flush=True)
                continue
            n_new = nr if tfree else nr - 1
            dT = rcost(m, n_new) - base
            # T accounting: test A: the unconditional T becomes a rotation (-1 T); j becomes Clifford (or T if odd quarter)
            if tfree:
                dT += -1.0 + (float(B[:, j].mean() * 0 + 1) if zclass(c) == 't' else 0.0)
            else:
                dT += 1.0 if zclass(c) == 't' else 0.0
            print(f'{test} rot {j} (op {cols[j]}) -> {c}: margin {m} ({m / m0:.3f}x) dToffEq {dT / 4:+.3f}', flush=True)
print('done %.0fs' % (time.time() - t0))
