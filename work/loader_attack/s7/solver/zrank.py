import sys; sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/solver')
from gf import *
from collections import Counter
z = np.load(sys.argv[1])
for b in map(int, sys.argv[2:]):
    V = z[f'V{b}']; o = int(z[f'o{b}']); l = int(z[f'l{b}']); Z = nullspace(V)
    E = (allvecs(len(Z))[1:] @ Z) & 1
    rk = np.array([rank(e.reshape(o, l)) for e in E])
    print('block', b, 'dimZ', len(Z), 'rank distribution', sorted(Counter(rk).items()))
    low = E[rk <= 4]
    for e in low[:10]:
        m = e.reshape(o, l); print('   rank', rank(m), 'out-support', ''.join(str(int(r.any())) for r in m), 'row space', rank(m), 'col space', rank(m.T))
