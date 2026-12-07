"""Which wires hold k bits (k = leading zero pairs of x) over time; zero-outcome mode, all x. Prints every STEP ops."""
import sys, numpy as np, sim
path, step = sys.argv[1], int(sys.argv[2])
h, ops = sim.parse(path); nq = sim.nqubits(h, ops)
x = np.arange(1, sim.NX + 1, dtype=np.int64)
lead = np.floor(np.log2(x)).astype(np.int64)
lead = np.where((1 << (lead + 1)) <= x, lead + 1, lead); lead = np.where((1 << lead) > x, lead - 1, lead)
k = (21 - lead) // 2
def pk(a):
    b = np.zeros(sim.W * 64, np.uint8); b[:sim.NX] = a
    return np.packbits(b, bitorder='little').view(np.uint64)
names = {'k0': pk(k & 1), 'k1': pk((k >> 1) & 1), 'k2': pk((k >> 2) & 1), 'k3': pk((k >> 3) & 1),
         'k>=1': pk(k >= 1), 'k>=2': pk(k >= 2), 'k>=4': pk(k >= 4), 'k>=8': pk(k >= 8)}
s = sim.Sim(nq, 'zero', 0)
for i, op in enumerate(ops):
    if i % step == 0:
        hit = []
        for q in range(22, nq):
            for nm, v in names.items():
                if np.array_equal(s.S[q] & sim.PADMASK, v): hit.append(f'q{q}={nm}')
                elif np.array_equal((s.S[q] ^ sim.PADMASK) & sim.PADMASK, v): hit.append(f'q{q}=~{nm}')
        print(i, ' '.join(hit), flush=True)
    s.step(op)
