import numpy as np, sys, time
"""GF(2) helpers on uint8 numpy arrays (rows = vectors)."""
import numpy as np
def rref(M):
    M = (np.array(M, dtype=np.uint8) & 1).copy(); r = 0; piv = []
    if M.ndim == 1: M = M[None]
    R, Cn = M.shape
    for c in range(Cn):
        if r == R: break
        p = np.nonzero(M[r:, c])[0]
        if len(p) == 0: continue
        p = p[0] + r
        if p != r: M[[r, p]] = M[[p, r]]
        nz = np.nonzero(M[:, c])[0]; nz = nz[nz != r]
        if len(nz): M[nz] ^= M[r]
        piv.append(c); r += 1
    return M[:r], piv
def rank(M):
    M = np.asarray(M)
    return len(rref(M)[1]) if M.size else 0
def nullspace(M):
    M = np.array(M, dtype=np.uint8)
    if M.ndim == 1: M = M[None]
    n = M.shape[1]; R, piv = rref(M); ps = set(piv)
    free = [c for c in range(n) if c not in ps]
    out = np.zeros((len(free), n), np.uint8)
    for i, f in enumerate(free):
        out[i, f] = 1
        for r, p in enumerate(piv):
            if R[r, f]: out[i, p] = 1
    return out
def solve(A, b):
    """one solution x of A x = b or None"""
    A = np.array(A, np.uint8); b = np.array(b, np.uint8).reshape(-1)
    M = np.hstack([A, b[:, None]]); R, piv = rref(M)
    n = A.shape[1]
    if n in piv: return None
    x = np.zeros(n, np.uint8)
    for r, p in enumerate(piv): x[p] = R[r, n]
    return x
def allvecs(k):
    idx = np.arange(1 << k); return ((idx[:, None] >> np.arange(k)) & 1).astype(np.uint8)
def span_all(K):
    k = len(K)
    if k == 0: return np.zeros((0, K.shape[1]), np.uint8)
    return (allvecs(k)[1:] @ K) & 1
class IncBasis:
    """incremental basis with pivot reduction (python ints) for fast independence tests"""
    def __init__(self, n): self.n = n; self.piv = {}
    @staticmethod
    def toint(v): return int.from_bytes(np.packbits(np.asarray(v, np.uint8)[::-1]).tobytes(), 'big')
    def reduce(self, x):
        while x:
            p = x.bit_length() - 1
            if p in self.piv: x ^= self.piv[p]
            else: return x
        return 0
    def add(self, x):
        x = self.reduce(x)
        if x: self.piv[x.bit_length() - 1] = x; return True
        return False
    def __len__(self): return len(self.piv)
    def copy(self):
        b = IncBasis(self.n); b.piv = dict(self.piv); return b

"""Simulated annealing over Z (dim a subspace of ann(C)) maximizing #c with dim ker(M_c) >= 2  (block pair-span search).
usage: zsa.py Cfile block a seed seconds"""
import numpy as np, sys, time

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
def products_from(S, G):
    """greedy products (c, plane) from Z = G A: returns list, rank, max possible rank"""
    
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


import base64, io, json, multiprocessing as mp
BLOBS = {"C_k3.npz": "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"}
JOBS = ["C_k3.npz:2:13:10:39000:2", "C_k3.npz:2:13:11:39000:3", "C_k3.npz:2:13:12:39000:4", "C_k3.npz:2:13:13:39000:6"]
def job(js):
    f, b, a, seed, secs, T0 = js.split(':'); b, a, seed, secs, T0 = int(b), int(a), int(seed), float(secs), float(T0)
    z = np.load(io.BytesIO(base64.b64decode(BLOBS[f]))); C = z[f'C{b}']; o = int(z[f'o{b}']); l = int(z[f'l{b}'])
    tag = f'{f[:-4]}_b{b}_a{a}_s{seed}'
    lf = open(f'/kaggle/working/log_{tag}.txt', 'w')
    def log(s): lf.write(s + '\n'); lf.flush()
    best, S = run(C, o, l, a, seed, secs, T0=T0, log=log)
    prods, half, rk, rkall, target = products_from(S, best[2])
    np.save(f'/kaggle/working/G_{tag}.npy', best[2])
    r = dict(tag=tag, good=int(best[1]), nprod=len(prods), half=half is not None, rank=rk, rank_all=rkall, target=target)
    log(json.dumps(r)); lf.close(); return r
if __name__ == '__main__':
    with mp.Pool(4) as p:
        with open('/kaggle/working/res.jsonl', 'w') as out:
            for r in p.imap_unordered(job, JOBS): out.write(json.dumps(r) + '\n'); out.flush(); print(r, flush=True)
