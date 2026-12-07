"""Standalone column data/model for the k14 search (Kaggle side).  x_g = (s_g (ns), kappa_g (25))."""
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gf import solve
class SlimCol:
    def __init__(self, d):
        self.__dict__.update(d)      # F (list e_h x 25), A (76 x 25 x ns), Delta (25 x 76), pairs (list (pu,pv,n)), M (nP x 25), keep, ns, eh, dead
        self.N = len(self.keep)
        self.Kcache = {}
    def K(self, sig):
        key = sig.tobytes()
        if key in self.Kcache: return self.Kcache[key]
        Km = np.zeros((25, self.ns), np.int64)
        for pu, pv, n in self.pairs:
            m = self.M[n]
            if sig[pu]: Km[:, pv] ^= m
            if sig[pv]: Km[:, pu] ^= m
        self.Kcache[key] = Km; return Km
    def cross(self, sig, S):
        out = np.zeros(25, np.int64)
        for a in range(len(S)):
            for b in range(a + 1, len(S)):
                i, j = S[a], S[b]
                for pu, pv, n in self.pairs:
                    if (sig[i][pu] & sig[j][pv]) ^ (sig[j][pu] & sig[i][pv]): out ^= self.M[n]
        return out
    def vrows(self, h, g, S, known):
        F = self.F[h].astype(np.int64); others = [i for i in S if i != g]
        Ah = self.A[h].astype(np.int64); L = Ah.copy(); rhs = self.Delta[:, h].astype(np.int64).copy()
        for i in others:
            si, ki = known[i]; L ^= self.K(si); rhs ^= (Ah @ si) & 1; rhs ^= ki
        if len(others) >= 2: rhs ^= self.cross({i: known[i][0] for i in others}, tuple(others))
        Rw = np.hstack([(F @ L) & 1, F])[:, self.keep].astype(np.uint8); b = ((F @ rhs) & 1).astype(np.uint8)
        return Rw, b
    def solve_group(self, members, known):
        rows, rhs = [], []
        for h, S in members:
            g = [i for i in S if i not in known]; assert len(g) == 1, (S, list(known))
            Rw, b = self.vrows(h, g[0], S, known); rows.append(Rw); rhs.append(b)
        x = solve(np.vstack(rows), np.concatenate(rhs))
        if x is None: return None
        full = np.zeros(self.ns + 25, np.uint8); full[self.keep] = x
        return full[:self.ns].astype(np.int64), full[self.ns:].astype(np.int64)
    def check(self, h, S, known):
        F = self.F[h].astype(np.int64); Ah = self.A[h].astype(np.int64); r = self.Delta[:, h].astype(np.int64).copy()
        for i in S: r ^= (Ah @ known[i][0]) & 1; r ^= known[i][1]
        if len(S) >= 2: r ^= self.cross({i: known[i][0] for i in S}, tuple(S))
        return not ((F @ r) & 1).any()
