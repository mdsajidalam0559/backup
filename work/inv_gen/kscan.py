"""Scan op range: report (op, wire) intervals where a wire equals a target k-function (or its complement), zero mode."""
import sys, numpy as np, sim
path, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); fn = sys.argv[4] if len(sys.argv) > 4 else 'k>=8'
h, ops = sim.parse(path); nq = sim.nqubits(h, ops)
x = np.arange(1, sim.NX + 1, dtype=np.int64)
lead = np.floor(np.log2(x)).astype(np.int64)
lead = np.where((1 << (lead + 1)) <= x, lead + 1, lead); lead = np.where((1 << lead) > x, lead - 1, lead)
k = (21 - lead) // 2
tv = {'k>=8': k >= 8, 'k>=4': k >= 4, 'k2': (k >> 2) & 1 == 1, 'k>=7': k >= 7}[fn]
b = np.zeros(sim.W * 64, np.uint8); b[:sim.NX] = tv; T = np.packbits(b, bitorder='little').view(np.uint64)
s = sim.Sim(nq, 'zero', 0); cur = {}
for i, op in enumerate(ops):
    if i >= hi: break
    s.step(op)
    if i < lo: continue
    now = set()
    for q in op[1]:
        pass
    for q in range(nq):
        v = s.S[q] & sim.PADMASK
        if np.array_equal(v, T): now.add((q, '+'))
        elif np.array_equal(v ^ sim.PADMASK, T): now.add((q, '-'))
    for key in now - set(cur): cur[key] = i
    for key in set(cur) - now:
        print('wire q%d%s = %s on ops [%d, %d]' % (key[0], key[1], fn, cur[key], i - 1), flush=True); del cur[key]
for key, st in cur.items(): print('wire q%d%s = %s on ops [%d, ...]' % (key[0], key[1], fn, st))
