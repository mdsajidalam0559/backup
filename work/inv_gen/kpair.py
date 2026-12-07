"""Wires that differ between x=y (k=8) and x=y*2^16 (k=0) lanes (same n), y in [16,47]; zero mode, at ops T."""
import sys, numpy as np, sim
path = sys.argv[1]; Ts = [int(a) for a in sys.argv[2:]]
h, ops = sim.parse(path); nq = sim.nqubits(h, ops)
ys = np.arange(16, 48); a = ys - 1; b = ys * 65536 - 1
s = sim.Sim(nq, 'zero', 0); i = 0
for T in Ts:
    while i < T: s.step(ops[i]); i += 1
    diff = []
    for q in range(nq):
        v = sim.unpack(s.S[q])
        d = (v[a] != v[b])
        if d.any(): diff.append('q%d:%d/%d' % (q, d.sum(), len(ys)))
    print(T, ' '.join(diff), flush=True)
