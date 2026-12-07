import pickle, numpy as np, decode9 as d, sys
sys.path.insert(0,'/home/sajid/Work/google_quantum_ai/work/loader_attack/s5')
from core import rank, nullspace, rref
L = pickle.load(open('desc44.pkl', 'rb'))
OUTS = d.OUTS
names = [f's{o//7}b{o%7}' for o in OUTS]
for k in sorted(L):
    P = L[k]; nc = [l for l in range(16) if l not in P['cols']]
    D = P['D'][OUTS].astype(np.uint8)
    def G(f): return f[:76*16].reshape(76,16)[:, nc].astype(np.uint8)
    T = np.array([(lambda g: (g ^ g[:, :1] ^ g[:1, :] ^ g[0, 0])[1:, 1:])(G(D[o])) for o in range(30)]).reshape(30, -1)
    K = nullspace(T.T)          # combinations c (in F^30) with c.T = 0
    desc = [' + '.join(names[i] for i in np.nonzero(r)[0]) for r in rref(K)[0]]
    print(f'k{k}: vanishing combos {len(K)}:', ' | '.join(desc))
