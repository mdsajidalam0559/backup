# unconditional (or conditioned) Toffoli-like ops whose action is nonzero only on lanes where some classical bit
# (or its negation) is 1 -> could be conditioned on that bit (saves executed Toffolis)
import numpy as np
from sim75 import *
h, ops = parse('base.kmx')
xs = sample_x(1 << 11, seed=6)
f = np.load('fires_base.npy') / 18366
res = {}
for mode, seed in (('rand', 1), ('rand', 2), ('rand', 3)):
    s = Sim(xs, 37, mode, seed)
    def hook(i, sm):
        op = ops[i]
        if op[0] not in TOF: return
        m = (sm.stack[-1] if op[3] is None else sm.stack[-1] & sm.bit(op[3])) & sm.pad
        S = sm.S
        if op[0] == 'CCX': act = S[op[1][0]] & S[op[1][1]] & m
        elif op[0] == 'CCZ': act = S[op[1][0]] & S[op[1][1]] & S[op[1][2]] & m
        else: act = S[op[1][0]] & (S[op[1][1]] ^ S[op[1][2]]) & m
        ok = set()
        for b, v in sm.bits.items():
            if not (act & ~v).any(): ok.add(('b', b))
            if not (act & v).any(): ok.add(('nb', b))
        if not act.any(): ok.add(('never',))
        res[i] = ok if i not in res else res[i] & ok
    s.run(ops, hook=hook)
n = 0
for i in sorted(res):
    good = [k for k in res[i] if k == ('never',) or k[1] != ops[i][3]]
    # useful only if the new condition has lower firing prob than current
    if good:
        n += 1
        if n <= 40: print(i, op_text(ops[i]), '%.3f' % f[i], sorted(good)[:6])
print('ops with a candidate condition:', n)
