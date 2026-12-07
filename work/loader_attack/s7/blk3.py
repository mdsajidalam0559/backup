import sys; sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/work/loader_attack/s7")
from blk2 import *
def block1(k):
    S = setup(k); B = blocks(S); M = S['M']
    Phi1 = nullspace(B['S23'])                 # 8 x 25
    T = S['T']; T1 = np.einsum('ao,ohl->ahl', Phi1, T) & 1    # 8 x 76 x 13
    Cvecs = T1.transpose(1, 0, 2).reshape(76, -1)              # bank h -> 104-vector (a-major)
    c1 = rank(Cvecs)
    idx = [n for n in range(len(M)) if (Phi1 @ M[n] & 1).any()]
    pv = []
    for n in idx:
        c = Phi1 @ M[n] & 1
        pv.append(np.kron(c, S['Q1'][n]) & 1); pv.append(np.kron(c, S['Q2'][n]) & 1)
    pv = np.array(pv, np.uint8)
    v1 = rank(pv); both = rank(np.vstack([pv, Cvecs]))
    return S, B, Phi1, T1, Cvecs, idx, pv, (c1, len(idx), v1, both)
if __name__ == '__main__':
    for k in map(int, sys.argv[1:]):
        S, B, Phi1, T1, Cvecs, idx, pv, st = block1(k)
        print(k, 'dim C1', st[0], 'block1 products', st[1], 'dim V1', st[2], 'dim V1+C1', st[3])
