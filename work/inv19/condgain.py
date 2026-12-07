# For each Toffoli-like op: candidate classical conditions c (bit b or its negation) such that the op acts only where c holds
# (on 3 HMR seeds). Gain = P(op executes now) - P(op executes AND c). Reports best per op, total.
import numpy as np, sys
from sim75 import *
h, ops = parse('base.kmx')
xs = sample_x(1 << 12, seed=6)
cand = {}; probs = {}
for mode, seed in (('rand', 1), ('rand', 2), ('rand', 3)):
    s = Sim(xs, 36, mode, seed)
    def hook(i, sm):
        op = ops[i]
        if op[0] not in TOF: return
        m = (sm.stack[-1] if op[3] is None else sm.stack[-1] & sm.bit(op[3])) & sm.pad
        S = sm.S
        if op[0] == 'CCX': act = S[op[1][0]] & S[op[1][1]] & m
        elif op[0] == 'CCZ': act = S[op[1][0]] & S[op[1][1]] & S[op[1][2]] & m
        else: act = S[op[1][0]] & (S[op[1][1]] ^ S[op[1][2]]) & m
        pm = sm.pc(m)
        ok = {}
        for b, v in sm.bits.items():
            if not (act & ~v).any(): ok[('b', b)] = sm.pc(m & v)
            if not (act & v).any(): ok[('nb', b)] = sm.pc(m & ~v)
        if not act.any(): ok[('never',)] = 0
        if i in cand:
            cand[i] = {k: cand[i][k] + ok[k] for k in cand[i] if k in ok}
            probs[i] += pm
        else:
            cand[i] = ok; probs[i] = pm
    s.run(ops, hook=hook)
N = 3 * s.N
rows = []
for i, c in cand.items():
    if not c: continue
    k, v = min(c.items(), key=lambda kv: kv[1])
    gain = (probs[i] - v) / N
    if gain > 1e-9: rows.append((gain, i, k, probs[i] / N, v / N))
rows.sort(reverse=True)
print('ops with gain', len(rows), 'total gain (Toffoli/shot, upper bound, overlaps ignored)', round(sum(r[0] for r in rows), 4))
for g, i, k, p, q in rows[:40]:
    print(f'{i:6d} {op_text(ops[i]):34s} p_now {p:.4f} p_new {q:.4f} gain {g:.4f} via {k}')
import pickle; pickle.dump(rows, open('condgain.pkl', 'wb'))
