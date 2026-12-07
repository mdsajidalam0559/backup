"""After CX(F3->Z0) at op T_INJ: do the special lanes x=y (y in [16,63]) still differ from their same-n partners x=4y
(k=7) in some wire OTHER than the flag wires? (if not, F3's information is lost -> irreversible). Zero mode."""
import sys, numpy as np, sim
kmx, f3, z0, tinj = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
flags = [int(a) for a in sys.argv[5].split(',')]; cps = [int(a) for a in sys.argv[6].split(',')]
h, ops = sim.parse(kmx); nq = sim.nqubits(h, ops)
ys = np.arange(16, 64); a = ys - 1; b = 4 * ys - 1
s = sim.Sim(nq, 'zero', 0)
for i, op in enumerate(ops):
    if i == tinj: s.step(['CX', (f3, z0), None, None, None])
    if i in cps:
        V = np.array([sim.unpack(s.S[q]) for q in range(nq)])
        other = [q for q in range(nq) if q not in flags]
        d = (V[other][:, a] != V[other][:, b]).any(axis=0)
        wires = [q for q in other if (V[q, a] != V[q, b]).any()]
        print(i, 'pairs distinguishable w/o flags: %d/%d' % (d.sum(), len(ys)), 'wires', wires[:12], flush=True)
    s.step(op)
    if i > max(cps): break
