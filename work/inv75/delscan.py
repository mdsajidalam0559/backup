#!/usr/bin/env python3
"""delscan.py -- (Kaggle) delete each Toffoli-like gate (and optionally each T gate) one at a time; on a sample of x
check x restored + scratch clean (two HMR seeds); if so, record phase-identical (exact cut) or the sample LP margin
after re-fitting the rotation angles.  Output: delscan.txt
"""
import os
import sys
import time
import numpy as np
from multiprocessing import Pool
from sim75 import parse, Sim, sample_x, margins, TOF
from rotlp import extract, solve

CIRC = os.environ.get('CIRC', 'base.kmx')
h, ops = parse(CIRC)
XS = sample_x(1 << 12, seed=9)
XS2 = sample_x(1 << 15, seed=10)
base_rand = Sim(XS, 37, 'rand', 1).run(ops)
PH0 = base_rand.phase()
cands = [i for i, op in enumerate(ops) if op[0] in TOF or (op[0] == 'Z_POW' and op[4].denominator == 4)]


def test(i):
    new = ops[:i] + ops[i + 1:]
    s = Sim(XS, 37, 'rand', 1).run(new)
    xok, dirty = s.final_ok()
    if not xok or dirty:
        return (i, 'dirty', None)
    s2 = Sim(XS, 37, 'rand', 2).run(new)
    xok2, dirty2 = s2.final_ok()
    if not xok2 or dirty2 or not np.array_equal(s2.phase(), s.phase()):
        return (i, 'seed-dependent', None)
    if np.array_equal(s.phase(), PH0):
        # exact on small sample: confirm on bigger sample with 3 modes
        okall = True
        for mode, seed in (('zero', 0), ('one', 0), ('rand', 5)):
            a = Sim(XS2, 37, mode, seed).run(new)
            b = Sim(XS2, 37, 'rand', 1).run(ops)
            okall &= a.final_ok()[0] and not a.final_ok()[1] and np.array_equal(a.phase(), b.phase())
        return (i, 'EXACT' if okall else 'exact-small-only', None)
    rot, B, ph = extract(new, XS)
    try:
        d, m = solve(XS, B, ph, verbose=False, it_max=15)
    except Exception as ex:
        return (i, 'lp-error', str(ex))
    return (i, 'phase-changed', m)


if __name__ == '__main__':
    t0 = time.time()
    rot, B, ph = extract(ops, XS)
    d, mb = solve(XS, B, ph, verbose=False)
    print('base sample LP margin', mb, 'candidates', len(cands), flush=True)
    out = open('delscan.txt', 'w')
    out.write(f'base_sample_lp {mb}\n')
    with Pool(os.cpu_count()) as p:
        for k, (i, st, m) in enumerate(p.imap_unordered(test, cands, chunksize=4)):
            if st != 'dirty':
                line = f'{i} {st} {m} {ops[i][0]} {ops[i][1]} cond={ops[i][3]}'
                print(line, flush=True)
                out.write(line + '\n'); out.flush()
            if k % 200 == 0:
                print('progress', k, '%.0fs' % (time.time() - t0), flush=True)
    print('done %.0fs' % (time.time() - t0))
