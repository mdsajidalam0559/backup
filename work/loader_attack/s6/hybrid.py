"""Hybrid guess-and-determine, linear completion step (k1, local, < 1 min).
Fix N-f products, project them out (quotient by Vfix), and recover f products by linear algebra:
every free product must satisfy Phi'(s (x) y) = 0 for the KNOWN Phi' = ann(Vfix + C) (m functionals).
usage: hybrid.py K resfile f [seed]"""
import sys, pickle, time, numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s5')
from core import Problem, rref, rank, nullspace, YS, PLANES, piece

def complete(P, fixed, f_needed):
    t = time.time()
    Vf = np.array([piece(s, YS[y]) for s, a, b in fixed for y in (a, b)], np.uint8)
    base, _ = rref(np.vstack([Vf, P.Cb]))
    Phi = nullspace(base)                         # m x 210
    m = len(Phi); G3 = Phi.reshape(m, 30, 7).astype(np.int64)
    K = {}
    for y in range(1, 128):
        K[y] = nullspace((G3 @ YS[y].astype(np.int64)) & 1)   # s with Phi(s(x)y)=0
    cands = []
    for a, b in PLANES:
        if len(K[a]) == 0 or len(K[b]) == 0: continue
        # intersection of row spaces K[a], K[b]
        A, B = K[a], K[b]
        M = np.vstack([A, B]).T                   # 30 x (ka+kb); null vectors (u,v): A^T u = B^T v
        Z = nullspace(M)
        for z in Z:
            s = (z[:len(A)].astype(np.int64) @ A) & 1
            if s.any(): cands.append((s.astype(np.uint8), a, b))
    # greedy independent selection extending Vf
    B = rref(Vf)[0] if len(Vf) else np.zeros((0, 210), np.uint8); got = []
    for s, a, b in cands:
        M = np.vstack([B, piece(s, YS[a]), piece(s, YS[b])])
        if rank(M) == len(B) + 2: B = rref(M)[0]; got.append((s, a, b))
    cov = len(B) + P.dimC - rank(np.vstack([B, P.Cb]))
    return dict(m=m, ncand=len(cands), got=len(got), cov=cov, sec=round(time.time() - t, 1)), got

if __name__ == '__main__':
    k = int(sys.argv[1]); r = pickle.load(open(sys.argv[2], 'rb')); f = int(sys.argv[3])
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    P = Problem(k)
    prods = [(np.array(s, np.uint8), a, b) for s, a, b in r['prods']]
    rng = np.random.default_rng(seed); idx = rng.permutation(len(prods))
    fixed = [prods[i] for i in idx[f:]]
    info, got = complete(P, fixed, f)
    print(dict(k=k, N=len(prods), f=f, **info), 'total', len(fixed) + info['got'], 'covers C' if info['cov'] == P.dimC else 'NOT covered')
