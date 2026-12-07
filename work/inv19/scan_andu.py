# scan: CCX ops whose target is 0 afterwards on every lane where executed (AND-uncompute) -> MBU candidates
import numpy as np
from sim75 import *
h, ops = parse('base.kmx')
xs = sample_x(1 << 13)
f = np.load('fires_base.npy')
cands = {}
for mode, seed in (('rand', 1), ('rand', 2), ('zero', 0)):
    s = Sim(xs, 36, mode, seed)
    res = {}
    def hook(i, sm):
        op = ops[i]
        if op[0] == 'CCX':
            m = sm.stack[-1] if op[3] is None else sm.stack[-1] & sm.bit(op[3])
            a, b, t = op[1]
            after = sm.S[t] ^ (sm.S[a] & sm.S[b] & m)
            res[i] = not (after & m & sm.pad).any()
    s.run(ops, hook=hook)
    for i, v in res.items():
        cands[i] = cands.get(i, True) and v
c = sorted(i for i, v in cands.items() if v)
print('CCX AND-uncompute candidates:', len(c), 'executed mass', sum(f[i] for i in c) / 18366)
for i in c[:60]:
    print(i, op_text(ops[i]), '%.3f' % (f[i] / 18366))
