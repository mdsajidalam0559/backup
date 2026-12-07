import sys, numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s8'); sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7')
from blk29 import S29
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/solver')
from gf import rank
for k in map(int, sys.argv[1:]):
    S = S29(k); M, Q1, Q2, T = S['M'], S['Q1'], S['Q2'], S['T']
    pv = [np.kron(M[n], q) & 1 for n in range(len(M)) for q in (Q1[n], Q2[n]) if q.any()]
    pv = np.array(pv, np.uint8); Cv = T.transpose(1, 0, 2).reshape(76, -1)
    halves = sum(1 for n in range(len(M)) if Q1[n].any() != Q2[n].any()); tails = sum(1 for n in range(len(M)) if not Q1[n].any() and not Q2[n].any())
    r = rank(pv); rc = rank(np.vstack([pv, Cv]))
    c = halves + 2 * tails
    print(f'k{k}: products {len(M)} pairvecs {len(pv)} rank {r} C-in-V {rc == r} halves {halves} tails {tails} corrections {c}  D+c = {r + c} -> T = {82 + (r + c + 1) // 2}')
