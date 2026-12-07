#!/usr/bin/env python3
"""fullrot.py -- (Kaggle) all-x rotation firing extraction + exact cutting-plane LP + single-rotation removal tests.

Inputs (cwd): sim75.py, rotlp.py, CIRC (env, default base.kmx).  Outputs: rot_<tag>.npz (packed B, phase, d, margins).
"""
import os
import time
import numpy as np
from fractions import Fraction
from sim75 import parse, Sim, MAXX, half_turns_to_units, reference
from rotlp import zclass

CIRC = os.environ.get('CIRC', 'base.kmx')
TAG = os.environ.get('TAG', 'base')
t0 = time.time()
h, ops = parse(CIRC)
rot = [i for i, op in enumerate(ops) if op[0] == 'Z_POW' and zclass(op[4]) == 'rotation']
nr = len(rot)
idx = {i: k for k, i in enumerate(rot)}
MAXX = int(os.environ.get('NX', MAXX))
xs_all = np.arange(1, MAXX + 1, dtype=np.int64)
B = np.zeros((MAXX, nr), np.uint8)
ph = np.zeros(MAXX, np.uint64)
CH = 1 << 19
for lo in range(0, MAXX, CH):
    xs = xs_all[lo:lo + CH]
    for mode, seed in (('rand', 11),) if lo else (('rand', 11), ('rand', 12)):
        s = Sim(xs, 37, mode, seed)
        Bc = np.zeros((len(xs), nr), np.uint8)

        def hook(i, sm):
            k = idx.get(i)
            if k is not None:
                op = ops[i]
                m = sm.stack[-1] if op[3] is None else sm.stack[-1] & sm.bit(op[3])
                Bc[:, k] = sm.unpack(sm.S[op[1][0]] & m)
        s.run(ops, hook=hook)
        xok, dirty = s.final_ok()
        assert xok and not dirty, (lo, xok, dirty)
        p = s.phase()
        if seed == 12:
            assert np.array_equal(Bc, B[lo:lo + len(xs)]) and np.array_equal(p, ph[lo:lo + len(xs)]), 'seed dependence'
        B[lo:lo + len(xs)] = Bc
        ph[lo:lo + len(xs)] = p
    print('chunk', lo, '%.0fs' % (time.time() - t0), flush=True)

tg, tol = reference(xs_all)
e0 = (ph - tg).view(np.int64)
tol = tol.astype(np.int64)
m0 = int((tol - np.abs(e0)).min())
print('base min margin', m0, 'worst ratio', float((np.abs(e0) / tol).max()), 'x', int(xs_all[np.argmin(tol - np.abs(e0))]), flush=True)
from scipy.optimize import linprog


def lp(fixed=None, it_max=60, verbose=False):
    fixed = fixed or {}
    e = e0.copy()
    for j, v in fixed.items():
        e += B[:, j].astype(np.int64) * int(v)
    free = [j for j in range(nr) if j not in fixed]
    Bf = B[:, free]
    S = 1e-6
    mm = tol - np.abs(e)
    active = np.argsort(mm)[:20000]
    for it in range(it_max):
        P = Bf[active].astype(np.float64)
        A = np.vstack([np.hstack([P, np.ones((len(P), 1))]), np.hstack([-P, np.ones((len(P), 1))])])
        b = np.concatenate([(tol[active] - e[active]) * S, (tol[active] + e[active]) * S])
        c = np.zeros(len(free) + 1); c[-1] = -1
        res = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * (len(free) + 1), method='highs')
        if res.status != 0:
            return None, None, res.message
        t = res.x[-1] / S
        df = np.round(res.x[:-1] / S).astype(np.int64)
        ee = e.copy()
        for k, j in enumerate(free):
            if df[k]:
                ee += Bf[:, k].astype(np.int64) * int(df[k])
        m = tol - np.abs(ee)
        viol = np.flatnonzero(m < t - 4)
        if verbose:
            print(f'  it {it} active {len(active)} LP {t:.6e} exact {m.min():.6e} viol {len(viol)}', flush=True)
        if len(viol) == 0:
            break
        active = np.unique(np.concatenate([active, viol[np.argsort(m[viol])[:20000]]]))
    d = np.zeros(nr, np.int64)
    for j, v in fixed.items():
        d[j] = v
    d[free] = df
    return d, int(m.min()), t


d, m1, t = lp(verbose=True)
print('LP full: min margin', m1, 'LP bound %.6e' % t, 'ratio', m1 / m0, 'T saved %.3f' % (nr * 0.56 * np.log2(m1 / m0)),
      flush=True)
angles = [ops[i][4] for i in rot]
new = [a + Fraction(int(dj), 1 << 63) for a, dj in zip(angles, d)]
np.savez(f'rot_{TAG}.npz', Bp=np.packbits(B, axis=0), ph=ph, d=d, m0=m0, m1=m1, rot=np.array(rot),
         angles=np.array([str(a) for a in angles]), new=np.array([str(a) for a in new]))
print('saved', flush=True)
if os.path.exists('skip_removal'):
    print('LP-only run, done %.0fs' % (time.time() - t0)); raise SystemExit(0)


def rcost(m, n):
    eps = np.pi * m / 2 ** 64 / n
    return n * (0.56 * np.log2(1 / eps) + 5.3)


base_T = rcost(m1, nr)
print('removal tests (angle -> nearest multiple of 1/4 half-turn); dToffEq = change in rotation+T cost / 4', flush=True)
for j in range(nr):
    a = angles[j]
    q = a * 4
    best = None
    for c in sorted({Fraction(int(np.floor(float(q))), 4), Fraction(int(np.ceil(float(q))), 4)}):
        dj = (half_turns_to_units(c) - half_turns_to_units(a)) & ((1 << 64) - 1)
        if dj >= 1 << 63:
            dj -= 1 << 64
        dd, mj, _ = lp({j: dj}, it_max=40)
        if dd is None or mj is None or mj <= 0:
            print(f' rot {j} -> {c}: infeasible (min {mj})', flush=True)
            continue
        extraT = float(B[:, j].mean()) if zclass(c) == 't' else 0.0
        dT = rcost(mj, nr - 1) + extraT - base_T
        print(f' rot {j} -> {c}: margin {mj} dToffEq {dT / 4:+.3f}', flush=True)
print('done %.0fs' % (time.time() - t0))
