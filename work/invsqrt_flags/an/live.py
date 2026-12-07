import sys, numpy as np, pickle
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/invsqrt_flags/an')
import kmsim
text = open(sys.argv[1]).read()
ops, regs = kmsim.parse(text)
sim = kmsim.Sim(ops, regs['x'])
nq = 1 + max(int(w[1:]) for w in kmsim.quantum_wires(ops))
nz = np.zeros(nq, bool)
for i in range(22): nz[i] = True
hist = np.zeros((len(ops) + 1, nq), bool)
hist[0] = nz
depth = np.zeros(len(ops) + 1, np.int16)
tof = np.zeros(len(ops) + 1, np.int32)
t = 0
for i, (kind, a, cond, ang, ln) in enumerate(ops):
    sim.step(i)
    for w in a:
        if w.startswith('q'):
            nz[int(w[1:])] = bool(sim.get(w).any())
    hist[i + 1] = nz
    depth[i + 1] = len(sim.stack) - 1
    if kind in kmsim.TOFFOLI_LIKE: t += 1
    tof[i + 1] = t
np.savez(sys.argv[2], hist=hist, depth=depth, tof=tof, lines=np.array([o[4] for o in ops]))
c = hist.sum(1)
print('ops', len(ops), 'nq', nq, 'max', c.max(), 'count at max', (c == c.max()).sum(), 'at>=45', (c >= 45).sum())
