"""Rebuild the FC18-M9 spec (input of tools/invsqrt_fc_s18m9q.py) from an emitted FC kmx: zero-outcome all-x
simulation up to the m9 HMR, then (pattern of the 16 role wires -> top value). Own code (inv_gen)."""
import sys, json, numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/inv_gen')
import sim
kmx, hmr_q, hmr_b, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
wires = sorted([15, 16, 17, 18, 19, 20, 21, 37, 12, 13, 14, 26, 30, 34, 32, 28])
h, ops = sim.parse(kmx)
s = sim.Sim(sim.nqubits(h, ops), 'zero', 0)
for i, op in enumerate(ops):
    if op[0] == 'HMR' and op[1][0] == hmr_q and op[2] == hmr_b:
        break
    s.step(op)
else:
    sys.exit('HMR not found')
print('stopped at op', i)
n = sim.NX
cols = [sim.unpack(s.S[w]).astype(np.int64) for w in wires]
tg = sim.unpack(s.S[hmr_q]).astype(np.int64)
key = np.zeros(n, np.int64)
for j, c in enumerate(cols):
    key |= c << j
o = np.argsort(key, kind='stable'); ks, ts = key[o], tg[o]
st = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
mx, mn = np.maximum.reduceat(ts, st), np.minimum.reduceat(ts, st)
print('patterns', len(st), 'function:', bool(np.array_equal(mx, mn)))
json.dump(dict(inputs=['q%d' % w for w in wires], rows=list(zip(ks[st].tolist(), mn.tolist())), target='q%d' % hmr_q, op=i), open(out, 'w'))
