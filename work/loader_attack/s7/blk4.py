import sys; sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/work/loader_attack/s7")
from blk2 import *
def contrib(S, n, Phi):
    """Phi m_n (x) P_n(h): (r x 76 x 13)"""
    c = Phi @ S['M'][n] & 1
    P = (S['A1'][n][:, None] & S['Q2'][n][None, :]) ^ (S['A2'][n][:, None] & S['Q1'][n][None, :])
    return (c[:, None, None] & P[None]).astype(np.uint8)
def analyze(k):
    S = setup(k); B = blocks(S); M = S['M']; T = S['T']
    Phi1 = nullspace(B['S23']); A3 = nullspace(B['S3'])     # 16 functionals incl Phi1
    # Phi2: complete Phi1 to basis of ann(S3)
    Phi2 = []
    base = Phi1.copy()
    for v in A3:
        if rank(np.vstack([base, v])) > rank(base): base = np.vstack([base, v]); Phi2.append(v)
    Phi2 = np.array(Phi2)
    rest = []
    full = base.copy()
    for i in range(25):
        v = np.zeros(25, np.uint8); v[i] = 1
        if rank(np.vstack([full, v])) > rank(full): full = np.vstack([full, v]); rest.append(v)
    Phi3 = np.array(rest)                                    # 9 functionals (8 + relation dir)
    out = []
    for b, Phi in ((1, Phi1), (2, Phi2), (3, Phi3)):
        Tb = np.einsum('ao,ohl->ahl', Phi, T) & 1
        prods = [n for n in range(len(M)) if (Phi @ M[n] & 1).any()]
        mine = [n for n in prods if B['cls'][n] == b]
        earlier = [n for n in prods if B['cls'][n] in range(1, b)]
        R = Tb.copy()
        for n in earlier: R ^= contrib(S, n, Phi)
        Cv = R.transpose(1, 0, 2).reshape(76, -1); pv = []
        for n in mine:
            c = Phi @ M[n] & 1
            if S['Q1'][n].any(): pv.append(np.kron(c, S['Q1'][n]) & 1)
            if S['Q2'][n].any(): pv.append(np.kron(c, S['Q2'][n]) & 1)
        pv = np.array(pv, np.uint8).reshape(-1, Cv.shape[1])
        # tails / others not in this block but touching it
        out.append(dict(b=b, nout=len(Phi), nprod=len(mine), ntouch_earlier=len(earlier), dimC=rank(Cv), dimV=rank(pv), dimVC=rank(np.vstack([pv, Cv])),
                        dimT=rank(Tb.transpose(1, 0, 2).reshape(76, -1))))
    return out
if __name__ == '__main__':
    for k in map(int, sys.argv[1:]):
        for r in analyze(k): print(k, r)
def spaces(k):
    S = setup(k); B = blocks(S); M = S['M']; T = S['T']
    Phi1 = nullspace(B['S23']); A3 = nullspace(B['S3'])
    base = Phi1.copy(); Phi2 = []
    for v in A3:
        if rank(np.vstack([base, v])) > rank(base): base = np.vstack([base, v]); Phi2.append(v)
    Phi2 = np.array(Phi2); full = base.copy(); rest = []
    for i in range(25):
        v = np.zeros(25, np.uint8); v[i] = 1
        if rank(np.vstack([full, v])) > rank(full): full = np.vstack([full, v]); rest.append(v)
    Phi3 = np.array(rest); res = {}
    for b, Phi in ((1, Phi1), (2, Phi2), (3, Phi3)):
        Tb = np.einsum('ao,ohl->ahl', Phi, T) & 1
        prods = [n for n in range(len(M)) if (Phi @ M[n] & 1).any()]
        mine = [n for n in prods if B['cls'][n] == b]; earlier = [n for n in prods if B['cls'][n] in range(1, b)]
        R = Tb.copy()
        for n in earlier: R ^= contrib(S, n, Phi)
        pv = []
        for n in mine:
            c = Phi @ M[n] & 1
            for q in (S['Q1'][n], S['Q2'][n]):
                if q.any(): pv.append(np.kron(c, q) & 1)
        res[b] = dict(Phi=Phi, R=R, Tb=Tb, pv=np.array(pv, np.uint8), mine=mine, earlier=earlier)
    return S, B, res
