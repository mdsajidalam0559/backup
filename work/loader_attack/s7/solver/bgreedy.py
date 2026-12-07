"""W-growth greedy for the block pair-span problem.
Ambient F^o (x) F^l (index o*l + j). Given C (rows), find products (c in F^o, plane Y in F^l) whose pair vectors span V >= C.
State: G = functionals vanishing on C + W; products valid iff c^T g y = 0 for all g in G, y in Y."""
import numpy as np, time, sys
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/solver')
from gf import *
def ints_of(rows):
    w = (1 << np.arange(rows.shape[1], dtype=object))
    return [int(sum(int(b) << i for i, b in enumerate(r))) for r in rows]
class BlockState:
    def __init__(self, C, o, l, G0=None, rng=None):
        self.o, self.l = o, l; self.n = o * l
        self.G = nullspace(C) if G0 is None else G0.copy()
        self.prods = []; self.basis = IncBasis(self.n); self.rng = rng or np.random.default_rng(0)
        self.CV = allvecs(o)[1:]          # all nonzero c
        self.YV = allvecs(l)              # all y (incl 0)
    @property
    def m(self): return len(self.G)
    def Gc_all(self, G=None):
        G = self.G if G is None else G
        G3 = G.reshape(len(G), self.o, self.l).astype(np.int64)
        return np.einsum('co,mol->cml', self.CV.astype(np.int64), G3) & 1      # (2^o-1) x m x l
    def pv(self, c, y): return np.kron(c, y) & 1
    def harvest(self, G=None, basis=None, prods=None, commit=True):
        """add greedily all valid products (k_c >= 2) that raise rank by 2; returns list"""
        G = self.G if G is None else G; basis = self.basis if basis is None else basis
        Gc = self.Gc_all(G); got = []
        order = self.rng.permutation(len(self.CV))
        for ci in order:
            K = nullspace(Gc[ci]) if len(G) else np.eye(self.l, dtype=np.uint8)
            if len(K) < 2: continue
            c = self.CV[ci]
            # reduce pair vectors c(x)K modulo basis, take independent ones
            vecs = [IncBasis.toint(self.pv(c, y)) for y in K]
            red = []; tmp = basis.copy(); idx = []
            for y, v in zip(K, vecs):
                if tmp.add(v): idx.append(y)
            while len(idx) >= 2:
                y1, y2 = idx[0], idx[1]; idx = idx[2:]
                basis.add(IncBasis.toint(self.pv(c, y1))); basis.add(IncBasis.toint(self.pv(c, y2)))
                got.append((c.copy(), y1.copy(), y2.copy()))
        if commit: self.prods.extend(got)
        return got
    def restrict(self, G, v):
        """G restricted to functionals vanishing on vector v"""
        d = (G.astype(np.int64) @ v.astype(np.int64)) & 1
        nz = np.nonzero(d)[0]
        if len(nz) == 0: return G
        i = nz[0]; G = G.copy()
        for j in nz[1:]: G[j] ^= G[i]
        return np.delete(G, i, 0)
    def directions(self, top=40):
        """votes: d (as vector c(x)y' representative) from near-valid products"""
        Gc = self.Gc_all(); votes = {}
        Ymat = self.YV[1:].T.astype(np.int64)                 # l x (2^l-1)
        wts = (1 << np.arange(self.m, dtype=np.int64)) if self.m < 62 else None
        for ci in range(len(self.CV)):
            K = nullspace(Gc[ci])
            if len(K) == 0: continue
            D = (Gc[ci].astype(np.int64) @ Ymat) & 1               # m x (2^l-1)
            keys = (wts[:, None] * D).sum(0)
            uk, first = np.unique(keys, return_index=True)
            for kk, f in zip(uk, first):
                if kk == 0: continue
                ent = votes.setdefault(int(kk), [0, ci, f + 1]); ent[0] += 1
        best = sorted(votes.items(), key=lambda t: -t[1][0])[:top]
        out = []
        for kk, (cnt, ci, yi) in best:
            out.append((cnt, self.pv(self.CV[ci], self.YV[yi])))
        return out
    def step(self, top=40):
        """choose direction with best true gain; returns gain"""
        cands = self.directions(top)
        best = None
        for cnt, v in cands:
            G2 = self.restrict(self.G, v); b2 = self.basis.copy()
            g = self.harvest(G2, b2, commit=False)
            if best is None or len(g) > best[0]: best = (len(g), G2, b2, g)
        if best is None: return -1
        self.G, self.basis = best[1], best[2]; self.prods.extend(best[3])
        return best[0]
    def done(self): return len(self.basis) == self.n - self.m
def run(C, o, l, seed=0, top=40, verbose=True, maxsteps=200):
    st = BlockState(C, o, l, rng=np.random.default_rng(seed)); t0 = time.time()
    st.harvest()
    if verbose: print(f'm={st.m} N={len(st.prods)} rank={len(st.basis)} target={st.n - st.m}', flush=True)
    for it in range(maxsteps):
        if st.done(): break
        g = st.step(top)
        if verbose: print(f'm={st.m} N={len(st.prods)} rank={len(st.basis)} target={st.n - st.m} gain={g} t={time.time()-t0:.0f}', flush=True)
    return st
