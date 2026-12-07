"""Apply our verified invsqrt cut (controlled-S gadget at ops 9440-9451 -> early Clifford phases) to the Almond Labs file.
Same op indices as on the ThemBones base (their own edit is at op ~17512); bit ids are matched structurally."""
import re, sim
from fractions import Fraction
h, ops = sim.parse('almond_inv.kmx')
t = lambda i: re.sub(r'\bb\d+\b', 'b#', sim.op_text(ops[i]))
assert ops[9440][0] == 'Z_POW' and ops[9440][1] == (6,)
want = {9441: 'CX q24 q23', 9442: 'CCX q23 q35 q21', 9443: 'CX q24 q23', 9444: 'Z_POW q21 0.25', 9445: 'CX q21 q6',
        9446: 'Z_POW q6 1.75', 9447: 'CX q21 q6', 9448: 'HMR q21 b#', 9449: 'CX q24 q23', 9450: 'CZ q23 q35 if b#', 9451: 'CX q24 q23'}
for i, s in want.items():
    assert t(i) == s, (i, t(i), s)
hb = re.search(r'\bb\d+\b', sim.op_text(ops[9448])).group(0)
assert hb in sim.op_text(ops[9450])
txt = '\n'.join(sim.op_text(o) for o in ops)
assert txt.count(hb) == 2, 'measured bit used elsewhere'
new = []
for i, op in enumerate(ops):
    if i == 120: new.append(['Z_POW', (32,), None, None, Fraction(1, 2)])
    if i == 145: new += [['CX', (33, 24), None, None, None], ['Z_POW', (24,), None, None, Fraction(3, 2)], ['CX', (33, 24), None, None, None]]
    if 9441 <= i <= 9451: continue
    if i == 9440:
        op = list(op); op[4] = op[4] - Fraction(1, 4)
    new.append(op)
sim.write_kmx('almond_plus.kmx', h, new)
print('written almond_plus.kmx', len(new), 'ops')
