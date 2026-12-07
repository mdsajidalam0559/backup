"""Column model with mixtures (Session 7).  group shift vectors sigma^i (i=0..4) for shiftable sides, kappa_i (25).
bank h with odd pattern set S: Delta(h) + sum_{i in S}(A_h s_i + kappa_i) + cross_S  in kill_h."""
import sys, pickle; sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/work/loader_attack/s7")
from colexport import *
def pattern_set(bvec):
    """b in F^4 -> odd subset of {0..4}: indices i (1..4) with b_{i-1}=1, plus 0 if popcount even"""
    S = [i + 1 for i in range(4) if bvec[i]]
    if len(S) % 2 == 0: S = [0] + S
    return tuple(S)
class ColModel:
    def __init__(self, cs):
        self.cs = cs; self.sh = cs.sh; ns = len(cs.sh)
        idx = {x: i for i, x in enumerate(cs.sh)}
        self.pairs = [(idx[(n, 'u')], idx[(n, 'v')], n) for (n, s) in cs.sh if s == 'u' and (n, 'v') in idx]
        self.Mside = np.array([cs.M[n] for n, _ in cs.sh], np.uint8)          # ns x 25
    def cross(self, sig, S):
        """sum_n m_n sum_{i<j in S} (s1^i s2^j + s1^j s2^i)  ; sig: dict i -> ns vector"""
        out = np.zeros(25, np.uint8)
        for a in range(len(S)):
            for b in range(a + 1, len(S)):
                i, j = S[a], S[b]
                for pu, pv, n in self.pairs:
                    if (sig[i][pu] & sig[j][pv]) ^ (sig[j][pu] & sig[i][pv]): out ^= self.cs.M[n]
        return out
    def Ahs(self, h, s):
        A = np.array([(m * oth[h]) for m, oth in self.cs.cols], np.uint8).T   # 25 x ns
        return (A.astype(np.int64) @ s.astype(np.int64)) & 1
