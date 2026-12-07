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
