#!/usr/bin/env python3
"""deltest.py -- for each Toffoli-like op in [lo, hi): delete it alone, run (outcomes all 0) to the end, and report
the ops whose deletion leaves the final STATE and the rotation phases unchanged (phase-only gadgets).
Usage: deltest.py circuit.kmx lo hi"""
import copy
import pickle
import sys

import numpy as np

import sim


MODE = sys.argv[4] if len(sys.argv) > 4 else 'rand'


def main():
    hdr, ops = sim.parse(sys.argv[1])
    lo, hi = int(sys.argv[2]), int(sys.argv[3])
    # base final
    sb = sim.Sim(39, MODE, 1)
    sb.run(ops)
    Sf, rotf, Pf = sb.S.copy(), sb.rot.copy(), sb.P.copy()
    s = sim.Sim(39, MODE, 1)
    s.run(ops, 0, lo)
    out = []
    for g in range(lo, hi):
        if ops[g][0] in sim.TOF:
            c = sim.Sim(39, MODE, 1)
            c.S = s.S.copy()
            c.P = s.P.copy()
            c.rot = s.rot.copy()
            c.bits = {k: v.copy() for k, v in s.bits.items()}
            c.rng = copy.deepcopy(s.rng)
            c.stack = [m.copy() for m in s.stack]
            c.run(ops, g + 1, len(ops))
            same = not ((c.S ^ Sf) & sim.PADMASK).any() and np.array_equal(c.rot, rotf)
            if same:
                d = (c.P ^ Pf) & sim.PADMASK
                out.append((g, sim.popcount(d)))
                d0 = 1
                print('PHASE-ONLY', g, sim.op_text(ops[g]), 'delta lanes', sim.popcount(d), flush=True)
        s.step(ops[g])
    pickle.dump(out, open('del_%d_%d.pkl' % (lo, hi), 'wb'))
    print('done', lo, hi, len(out))


if __name__ == '__main__':
    main()
