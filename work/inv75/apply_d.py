#!/usr/bin/env python3
"""apply_d.py BASE.kmx ROT.npz OUT_STEM -- apply LP angle deltas d (2^-64 turn units) to the rotations,
write OUT_STEM.kmx / OUT_STEM.kmb, check the kmb round trip of every angle in units, and report the sample margin."""
import sys
from fractions import Fraction
import numpy as np
import kickmix as km
from sim75 import parse, write_kmx, Sim, sample_x, margins, half_turns_to_units, check
from rotlp import zclass

base, rz, out = sys.argv[1:4]
h, ops = parse(base)
r = np.load(rz)
d = r['d']
rot = [i for i, op in enumerate(ops) if op[0] == 'Z_POW' and zclass(op[4]) == 'rotation']
assert list(r['rot']) == rot
new = [list(o) for o in ops]
for k, i in enumerate(rot):
    new[i][4] = ops[i][4] + Fraction(int(d[k]), 1 << 63)
    assert zclass(new[i][4]) == 'rotation'
write_kmx(out + '.kmx', h, new)
c = km.Circuit.from_file(out + '.kmx', format='kmx')
c.to_file(out + '.kmb', format='kmb')
c.to_file(out + '_rt.kmx', format='kmx')
h2, ops2 = parse(out + '_rt.kmx')
bad = [i for i in rot if half_turns_to_units(ops2[i][4]) != half_turns_to_units(new[i][4])]
print('angle round-trip unit mismatches:', bad)
xs = sample_x(1 << 16, seed=5)
s = Sim(xs, 37, 'rand', 3).run(new)
m, e = margins(xs, s.phase())
s0 = Sim(xs, 37, 'rand', 3).run(ops)
m0, _ = margins(xs, s0.phase())
print('sample min margin new', int(m.min()), 'base', int(m0.min()), 'expected full-x', int(r['m1']))
print('x ok / dirty', s.final_ok())
