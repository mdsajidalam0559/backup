import numpy as np
from sim75 import *
h, ops = parse('base.kmx')
rng = np.random.default_rng(1)
xs = np.unique(np.concatenate([np.arange(1, 1 << 16), rng.integers(1 << 16, MAXX + 1, 1 << 16)]))
cnt = {}
for mode, seed in (('rand', 1), ('rand', 2)):
    s = Sim(xs, 37, mode, seed)
    def hook(i, sm):
        op = ops[i]
        if op[0] not in TOF: return
        m = (sm.stack[-1] if op[3] is None else sm.stack[-1] & sm.bit(op[3])) & sm.pad
        S = sm.S
        if op[0] == 'CCX': a = S[op[1][0]] & S[op[1][1]] & m
        elif op[0] == 'CCZ': a = S[op[1][0]] & S[op[1][1]] & S[op[1][2]] & m
        else: a = S[op[1][0]] & (S[op[1][1]] ^ S[op[1][2]]) & m
        if a.any() and sm.pc(a) < 2000:
            st = set(xs[sm.unpack(a).astype(bool)].tolist())
        elif a.any():
            st = None
        else:
            st = set()
        if i in cnt and cnt[i] is not None and st is not None: cnt[i] |= st
        elif i not in cnt: cnt[i] = st
        else: cnt[i] = None
    s.run(ops, hook=hook)
f = np.load('fires_base.npy') / 18366
rare = [(i, sorted(v)) for i, v in cnt.items() if v is not None]
tot = 0
for i, v in sorted(rare):
    tot += f[i]
    print(i, op_text(ops[i]), 'p=%.3f' % f[i], 'n_x', len(v), 'max x', max(v) if v else None, v[:12])
print('rare ops', len(rare), 'executed mass', tot)
