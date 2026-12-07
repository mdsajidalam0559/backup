import numpy as np, sys
sys.path.insert(0,'../inv37'); import sim
h, ops = sim.parse('v9.kmx')
res = {}
for mode in ('zero','one'):
    s = sim.Sim(37, mode, 1)
    s.run(ops, 0, 16639)
    res[mode] = sim.unpack(s.S[0] & s.stack[-1])
w = res['zero']
print('mode-dependent:', int((res['zero'] != res['one']).sum()))
z = np.flatnonzero(w == 0) + 1
print('w=0 count', len(z), 'first', z[:40], 'last', z[-10:])
s = sim.Sim(37, 'zero', 1)
rots = []
for i, op in enumerate(ops):
    if op[0] == 'Z_POW':
        rots.append((i + 1, sim.op_text(op)[:30], sim.unpack(s.S[op[1][0]] & s.mask(op))))
    s.step(op)
for i, t, f in rots:
    print(i, t, 'eq w' if np.array_equal(f, w) else ('eq ~w' if np.array_equal(f, 1 - w) else ''), 'P1=%.4f' % f.mean())
