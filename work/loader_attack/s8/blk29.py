import sys, pickle, numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7'); sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/solver')
import dec8
from dec8 import *
V22 = '/home/sajid/Work/google_quantum_ai/work/v22/stage/dfthcsos/submission.npz'
W22 = np.load(V22)['angle_words'].astype(np.int64)
L29 = pickle.load(open('/home/sajid/Work/google_quantum_ai/work/loader_attack/s8/gp29_desc.pkl', 'rb'))
def S29(k): return setup(k, W=W22, P=L29[k])
def auto_groups(S):
    M = S['M']; nP = len(M); Q1, Q2 = S['Q1'], S['Q2']
    nt = [n for n in range(nP) if Q1[n].any() or Q2[n].any()]
    sr = [rank(M[nt[i:]]) for i in range(len(nt))]
    i2 = min(i for i in range(len(nt)) if sr[i] <= 16); i3 = min(i for i in range(len(nt)) if sr[i] <= 9)
    S3 = rref(M[nt[i3:]])[0]; S23 = rref(M[nt[i2:]])[0]
    g = [[], [], []]
    for n in nt:
        if rank(np.vstack([S3, M[n]])) == rank(S3): g[2].append(n)
        elif rank(np.vstack([S23, M[n]])) == rank(S23): g[1].append(n)
        else: g[0].append(n)
    return g
if __name__ == '__main__':
    for k in map(int, sys.argv[1:]):
        S = S29(k); print(k, 'model residual', check_model(S))
        groups = auto_groups(S); print(' group sizes', [len(x) for x in groups], 'halves', [n for n in range(len(S['M'])) if (S['Q1'][n].any()) != (S['Q2'][n].any())])
        Psi = groups_decomp(S, groups)
        for b in range(3): block_info(S, groups, Psi, b)
