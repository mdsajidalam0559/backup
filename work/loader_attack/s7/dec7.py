# decode a goodpjw-format wired loader into (fan-out, q1, alpha, q2, beta, special-column parts)
import sys; sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7'); sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s5')
from lib7 import *
from core import rref, nullspace, rank
def split(x, cols):
    """x: NV truth table. On normal columns x = alpha(h) + q(l). returns q (16, q[l0]=0), alpha (77), ok"""
    X = np.zeros((77, 16), np.int8) - 1
    X[BANK, LOW] = x
    norm = [l for l in range(16) if l not in cols]; l0 = norm[0]
    alpha = X[:, l0].copy(); q = (X[0, :] ^ alpha[0]) if True else None
    q = (X[0] ^ X[0, l0]) & 1
    ok = True
    for h in range(77):
        for l in norm:
            if X[h, l] < 0: continue
            if X[h, l] != (alpha[h] ^ q[l]): ok = False
    return q.astype(np.uint8), alpha.astype(np.int8), ok
def decode(P):
    F, U, V = ops_of(P); cols = P['cols']; out = []
    for n in range(len(U)):
        q1, a1, ok1 = split(U[n], cols); q2, a2, ok2 = split(V[n], cols)
        out.append((q1, a1, q2, a2, ok1 and ok2))
    return out
if __name__ == '__main__':
    k = int(sys.argv[1]); L = gp_desc(); P = L[k]; d = decode(P)
    print('all split ok', all(x[4] for x in d))
    norm = [l for l in range(16) if l not in P['cols']]
    M = P['M'].astype(np.uint8); nP = len(M)
    print('fan-out rank', rank(M))
    sr = [rank(M[nP - m:]) for m in range(0, nP + 1, 5)]
    print('suffix ranks (step 5):', sr)
    pr = [rank(M[:m]) for m in range(0, nP + 1, 5)]
    print('prefix ranks (step 5):', pr)
    Y = np.array([[x[0][norm], x[2][norm]] for x in d])  # nP x 2 x 14
    zero = [n for n in range(nP) if not Y[n].any()]
    print('products with q1=q2=0 on normal cols:', zero)
