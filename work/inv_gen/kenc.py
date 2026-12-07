"""At op T (zero mode), list wires that vanish on all k=0 lanes and show, per k, the fraction of lanes where they are 1.
Also: is k a function of these wires alone (per-pattern purity)?"""
import sys, numpy as np, sim
path = sys.argv[1]; Ts = [int(a) for a in sys.argv[2:]]
h, ops = sim.parse(path); nq = sim.nqubits(h, ops)
x = np.arange(1, sim.NX + 1, dtype=np.int64)
lead = np.floor(np.log2(x)).astype(np.int64)
lead = np.where((1 << (lead + 1)) <= x, lead + 1, lead); lead = np.where((1 << lead) > x, lead - 1, lead)
k = (21 - lead) // 2
s = sim.Sim(nq, 'zero', 0); i = 0
for T in Ts:
    while i < T: s.step(ops[i]); i += 1
    V = {q: sim.unpack(s.S[q]).astype(bool) for q in range(nq)}
    kw = [q for q in range(nq) if V[q].any() and not V[q][k == 0].any()]
    print('T', T, 'k-only wires', kw)
    for q in kw:
        print('  q%d ' % q + ' '.join('%d:%.2f' % (kk, V[q][k == kk].mean()) for kk in range(1, 11)))
    key = np.zeros(len(x), np.int64)
    for j, q in enumerate(kw): key |= V[q].astype(np.int64) << j
    pure = all(len(set(k[key == u])) == 1 for u in np.unique(key))
    print('  k is a function of these wires:', pure, ' patterns', len(np.unique(key)))
