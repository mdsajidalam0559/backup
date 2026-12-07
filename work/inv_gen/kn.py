import sys, numpy as np, sim
path = sys.argv[1]; Ts = [int(a) for a in sys.argv[2:]]
h, ops = sim.parse(path); nq = sim.nqubits(h, ops)
ys = np.array([16, 17, 33, 47]); lanes = {'k8 x=y': ys - 1, 'k0 x=y<<16': ys * 65536 - 1, 'k9 x=y>>2': None}
s = sim.Sim(nq, 'zero', 0); i = 0
for T in Ts:
    while i < T: s.step(ops[i]); i += 1
    V = np.array([sim.unpack(s.S[q]) for q in range(nq)])
    print('T', T)
    for nm in ('k8 x=y', 'k0 x=y<<16'):
        for L in lanes[nm]:
            print('  %-12s x=%8d  ' % (nm, L + 1) + ''.join(str(int(b)) for b in V[::-1, L]))
