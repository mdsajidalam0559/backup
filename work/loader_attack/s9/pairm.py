import pickle, numpy as np, decode9 as d, sys
sys.path.insert(0,'/home/sajid/Work/google_quantum_ai/work/loader_attack/s5')
from core import rank
from collections import Counter
L = pickle.load(open('desc44.pkl', 'rb'))
OUTS = d.OUTS
for k in sorted(L):
    P = L[k]; F = P['F'].astype(np.uint8)
    U = (P['U'] @ F) & 1; V = (P['V'] @ F) & 1
    nc = [l for l in range(16) if l not in P['cols']]
    def G(f): return f[:76*16].reshape(76,16)[:, nc].astype(np.uint8)   # 76 banks x normal cols
    def r0(f):
        g = G(f); return not (g ^ g[:, :1] ^ g[:1, :] ^ g[0, 0]).any()
    ok = Counter((r0(U[n]), r0(V[n])) for n in range(len(U)))
    # normal-column mixed tensor of D over outputs: T[o] = mixed part (76-1) x (nc-1)
    D = P['D'][OUTS].astype(np.uint8)
    T = np.array([ (lambda g: (g ^ g[:, :1] ^ g[:1, :] ^ g[0, 0])[1:, 1:])(G(D[o])) for o in range(30)])   # 30 x 75 x (nc-1)
    hi = T.transpose(1, 0, 2).reshape(75, -1); lo = T.transpose(2, 0, 1).reshape(len(nc)-1, -1)
    print(f'k{k}: operand rank0 on normal cols {dict(ok)} | T ranks: bank {rank(hi)} low {rank(lo)} out {rank(T.reshape(30,-1))} | normal cols {len(nc)}')
