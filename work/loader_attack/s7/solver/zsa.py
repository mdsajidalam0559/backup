"""Simulated annealing over Z (dim a subspace of ann(C)) maximizing #c with dim ker(M_c) >= 2  (block pair-span search).
usage: zsa.py Cfile block a seed seconds"""
import numpy as np, sys, time
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/solver')
from gf import rref, nullspace, rank
def toints(M):  # rows of bits (n x l) -> ints
    w = (1 << np.arange(M.shape[-1])).astype(np.int64)
    return (M.astype(np.int64) * w).sum(-1)
def batch_rank(R, nbits):
    """R: (B, r) int64 rows; returns ranks (B,)"""
    R = R.copy(); B, r = R.shape; rk = np.zeros(B, np.int64); used = np.zeros((B, r), bool)
    for b in range(nbits - 1, -1, -1):
        has = ((R >> b) & 1).astype(bool) & ~used
        any_ = has.any(1); piv = has.argmax(1)
        idx = np.nonzero(any_)[0]
        if len(idx) == 0: continue
        prow = R[idx, piv[idx]]
        used[idx, piv[idx]] = True; rk[idx] += 1
        mask = ((R[idx] >> b) & 1).astype(bool); mask[np.arange(len(idx)), piv[idx]] = False
        R[idx] = np.where(mask, R[idx] ^ prow[:, None], R[idx])
    return rk
class ZS:
    def __init__(self, C, o, l, a, rng):
        self.o, self.l, self.a = o, l, a; self.rng = rng
        A = nullspace(rref(C)[0]); self.A = A; self.m0 = len(A)
        self.aint = toints(A.reshape(self.m0, o, l))          # m0 x o
        cs = np.arange(1, 1 << o); self.cbits = ((cs[:, None] >> np.arange(o)) & 1).astype(bool)
        G = np.zeros((a, self.m0), np.uint8)
        while rank(G) < a: G = rng.integers(0, 2, (a, self.m0)).astype(np.uint8)
        self.G = G
    def zint(self, G):
        # Z rows (a x o) ints = G @ aint (xor)
        Z = np.zeros((len(G), self.o), np.int64)
        for r in range(self.m0):
            sel = G[:, r].astype(bool)
            Z[sel] ^= self.aint[r]
        return Z
    def kd(self, G):
        Z = self.zint(G)                                       # a x o
        Mc = np.zeros((len(self.cbits), len(G)), np.int64)
        for oo in range(self.o):
            Mc[self.cbits[:, oo]] ^= Z[:, oo]
        return self.l - batch_rank(Mc, self.l)
def score(k): return int((k >= 2).sum()) * 8 + int((k == 1).sum())
def run(C, o, l, a, seed, secs, T0=3.0, log=print):
    rng = np.random.default_rng(seed); S = ZS(C, o, l, a, rng)
    k = S.kd(S.G); sc = score(k); best = (sc, (k >= 2).sum(), S.G.copy()); t0 = time.time(); it = 0
    while time.time() - t0 < secs:
        it += 1; G2 = S.G.copy(); i = rng.integers(a)
        if rng.random() < 0.5: G2[i, rng.integers(S.m0)] ^= 1
        else: G2[i] = rng.integers(0, 2, S.m0)
        if rank(G2) < a: continue
        k2 = S.kd(G2); s2 = score(k2)
        T = T0 * max(0.05, 1 - (time.time() - t0) / secs)
        if s2 >= sc or rng.random() < np.exp((s2 - sc) / T):
            S.G, sc, k = G2, s2, k2
            if sc > best[0]: best = (sc, int((k >= 2).sum()), G2.copy())
        if it % 2000 == 0: log(f'it {it} t {time.time()-t0:.0f} score {sc} good {(k>=2).sum()} k1 {(k==1).sum()} best_good {best[1]}')
    return best, S
if __name__ == '__main__':
    z = np.load(sys.argv[1]); b = int(sys.argv[2]); a = int(sys.argv[3]); seed = int(sys.argv[4]); secs = float(sys.argv[5])
    C = z[f'C{b}']; o = int(z[f'o{b}']); l = int(z[f'l{b}'])
    # their V for reference: count good c for their Z
    V = z[f'V{b}']; Zt = nullspace(V); St = ZS(C, o, l, a, np.random.default_rng(0))
    kt = []
    Zi = toints(Zt.reshape(len(Zt), o, l)); Mc = np.zeros((len(St.cbits), len(Zt)), np.int64)
    for oo in range(o): Mc[St.cbits[:, oo]] ^= Zi[:, oo]
    kt = l - batch_rank(Mc, l); print('their Z: dim', len(Zt), 'good c', (kt >= 2).sum(), 'k1', (kt == 1).sum(), flush=True)
    best, S = run(C, o, l, a, seed, secs, log=lambda s: print(s, flush=True))
    print('BEST good', best[1])
def products_from(S, G):
    """greedy products (c, plane) from Z = G A: returns list, rank, max possible rank"""
    from gf import IncBasis
    Z = (G.astype(np.int64) @ S.A.astype(np.int64)) & 1
    o, l = S.o, S.l; Z3 = Z.reshape(len(Z), o, l); allv = IncBasis(o * l); basis = IncBasis(o * l); prods = []; ones = []
    for ci, cb in enumerate(S.cbits):
        c = cb.astype(np.uint8); Mc = (np.einsum('o,zol->zl', c, Z3)) & 1
        K = nullspace(Mc)
        for y in K: allv.add(IncBasis.toint(np.kron(c, y) & 1))
        ind = []
        tmp = basis.copy()
        for y in K:
            if tmp.add(IncBasis.toint(np.kron(c, y) & 1)): ind.append(y)
        while len(ind) >= 2:
            y1, y2 = ind[0], ind[1]; ind = ind[2:]
            basis.add(IncBasis.toint(np.kron(c, y1) & 1)); basis.add(IncBasis.toint(np.kron(c, y2) & 1)); prods.append((c, y1, y2))
        if len(ind) == 1: ones.append((c, ind[0]))
    half = None
    for c, y in ones:
        if basis.add(IncBasis.toint(np.kron(c, y) & 1)): half = (c, y); break
    return prods, half, len(basis), len(allv), o * l - len(Z)
