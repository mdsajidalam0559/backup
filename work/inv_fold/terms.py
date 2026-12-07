#!/usr/bin/env python3
"""terms.py -- list T-class Z_POW terms of the circuit with their context, and the b743 snapshots at each
conditional CS gadget."""
import sys
from fractions import Fraction

from lanesim import LaneSim, sim, zclass, popc

path = sys.argv[1] if len(sys.argv) > 1 else 'v9.kmx'
hdr, ops = sim.parse(path)
s = LaneSim(nl=2048)
for i, op in enumerate(ops):
    if op[0] == 'Z_POW' and zclass(op[4]) != 'rotation':
        q = op[1][0]
        m = s.mask(op)
        v = s.W[q]
        cs = s.csym[1:]
        print('%6d %-28s depth %d  P(mask)=%.3f P(val|mask)=%.3f  ctx=%s' % (
            i + 1, sim.op_text(op), len(s.stack) - 1, popc(m) / s.n, popc(v & m) / max(1, popc(m)),
            [None if c is None else sorted(s.hmr_time[e] + 1 for e in c) for c in cs]
            + ([None if s.bsym.get(op[3]) is None else sorted(s.hmr_time[e] + 1 for e in s.bsym[op[3]])]
               if op[3] is not None else [])))
    s.step(op, i)
print('hmr events', s.hmr_count, 'final phase nonzero lanes (excluding rotations)', int((s.phase != 0).sum()))
