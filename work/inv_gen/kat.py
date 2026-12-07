import sys, numpy as np, sim
path, T = sys.argv[1], int(sys.argv[2]); qs = [int(a) for a in sys.argv[3].split(',')]
h, ops = sim.parse(path); nq = sim.nqubits(h, ops)
x = np.arange(1, sim.NX + 1, dtype=np.int64)
lead = np.floor(np.log2(x)).astype(np.int64)
lead = np.where((1 << (lead + 1)) <= x, lead + 1, lead); lead = np.where((1 << lead) > x, lead - 1, lead)
k = (21 - lead) // 2
s = sim.Sim(nq, 'zero', 0)
for i in range(T): s.step(ops[i])
for q in qs:
    v = sim.unpack(s.S[q]).astype(bool)
    print('q%d at %d: ' % (q, T) + ' '.join('%d:%.3f' % (kk, v[k == kk].mean()) for kk in range(11)))
