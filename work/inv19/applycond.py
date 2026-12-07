"""applycond.py OUT.kmx i:b [i:b ...] -- condition op i on NOT bit b (exact if op never acts where b=1).
Emits: BIT_INVERT b ; [PUSH_CONDITION if c] ; OP if b ; [POP_CONDITION] ; BIT_INVERT b   (BIT_INVERT outside any push)"""
import sys
from sim75 import parse, write_kmx
h, ops = parse('base.kmx')
mods = {int(a.split(':')[0]): int(a.split(':')[1]) for a in sys.argv[2:]}
new = []
for i, op in enumerate(ops):
    if i not in mods:
        new.append(op); continue
    b = mods[i]; name, qs, bit, cond, ang = op
    new.append(['BIT_INVERT', (), b, None, None])
    if cond is not None: new.append(['PUSH_CONDITION', (), None, cond, None])
    new.append([name, qs, bit, b, ang])
    if cond is not None: new.append(['POP_CONDITION', (), None, None, None])
    new.append(['BIT_INVERT', (), b, None, None])
write_kmx(sys.argv[1], h, new)
print('wrote', sys.argv[1], len(new), 'ops')
