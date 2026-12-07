import numpy as np, pickle
from sim75 import *
h, ops = parse('base.kmx')
rows = pickle.load(open('condgain.pkl','rb')); ids = {r[1] for r in rows}
xs = sample_x(1 << 16, seed=11)
s = Sim(xs, 36, 'rand', 7); acts = {}
def hook(i, sm):
    if i not in ids: return
    op = ops[i]; m = (sm.stack[-1] if op[3] is None else sm.stack[-1] & sm.bit(op[3])) & sm.pad; S = sm.S
    act = S[op[1][0]] & S[op[1][1]] & m
    acts[i] = (sm.pc(act), np.nonzero(sm.unpack(act))[0][:8])
s.run(ops, hook=hook)
for g, i, k, p, q in rows:
    n, idx = acts[i]
    print(i, op_text(ops[i]), 'acts on', n, 'of', s.N, 'lanes; x e.g.', xs[idx].tolist(), 'cond', k)
