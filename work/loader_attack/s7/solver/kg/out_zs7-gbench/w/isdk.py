"""Host side of isdk.c: virtual-bank ISD on CPU (ctypes) or GPU (CuPy RawKernel)."""
import numpy as np, ctypes, os, sys
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
from gf import rref, nullspace, rank
W = 5
def reduce_cols(R):
    """drop columns so that R has full column rank (null directions removed); returns R', kept column indices"""
    K = nullspace(R)
    if len(K) == 0: return R, np.arange(R.shape[1])
    Kr, piv = rref(K); keep = np.array([c for c in range(R.shape[1]) if c not in set(piv)])
    return R[:, keep], keep
def pack(R, b):
    n, N = R.shape; assert N + 1 <= 64 * W
    full = np.hstack([R, b[:, None]]).astype(np.uint64); out = np.zeros((n, W), np.uint64)
    for c in range(N + 1): out[:, c >> 6] |= full[:, c] << np.uint64(c & 63)
    return out
class VB:
    """virtual banks: list of (real_id, rows (e x N uint8), rhs (e,))"""
    def __init__(self, N, nreal):
        self.N, self.nreal = N, nreal; self.v = []
    def add(self, real, R, b, tag=None): self.v.append((real, R, b, tag))
    def arrays(self):
        rows = []; vstart = []; vcount = []; vreal = []; pos = 0
        for real, R, b, tag in self.v:
            vstart.append(pos); vcount.append(len(R)); vreal.append(real); rows.append(pack(R, b)); pos += len(R)
        rows = np.vstack(rows)
        by = [[] for _ in range(self.nreal)]
        for i, (real, *_ ) in enumerate(self.v): by[real].append(i)
        rstart = np.cumsum([0] + [len(x) for x in by[:-1]]).astype(np.int32); rcnt = np.array([len(x) for x in by], np.int32)
        rv = np.array([i for x in by for i in x], np.int32)
        return dict(rows=rows, vstart=np.array(vstart, np.int32), vcount=np.array(vcount, np.int32), vreal=np.array(vreal, np.int32),
                    rstart=rstart, rcnt=rcnt, rv=rv)
def parse_out(out, pos):
    groups = []; i = 0; pos = min(pos, len(out))
    while i < pos:
        n = out[i]
        if n <= 0 or i + 1 + n > pos: break
        groups.append(tuple(int(x) for x in out[i + 1:i + 1 + n])); i += 1 + n
    return groups
class CPU:
    def __init__(self):
        so = f'{H}/libisdk.so'
        if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(f'{H}/isdk.c'):
            os.system(f'gcc -O2 -shared -fPIC -o {so} {H}/isdk.c -lm')
        self.lib = ctypes.CDLL(so)
    def run(self, A, N, allowed, weight, need, maxrank, nthreads, tid0=0, seed=1, outcap=1 << 20):
        P = lambda a, t: a.ctypes.data_as(ctypes.POINTER(t)); I = ctypes.c_int
        out = np.zeros(outcap, np.int32); pos = np.zeros(1, np.int32); st = np.zeros(8, np.int32)
        al = np.asarray(allowed, np.int32); wt = np.asarray(weight, np.float32)
        self.lib.isd_batch(I(nthreads), ctypes.c_uint64(tid0), I(N), P(A['rows'], ctypes.c_uint64), P(A['vstart'], I), P(A['vcount'], I), P(A['vreal'], I),
                           P(A['rstart'], I), P(A['rcnt'], I), P(A['rv'], I), I(len(A['rcnt'])), P(al, I), P(wt, ctypes.c_float),
                           I(need), I(maxrank), ctypes.c_uint64(seed), P(out, I), I(outcap), P(pos, I), P(st, I))
        return parse_out(out, int(pos[0])), st
class GPU:
    def __init__(self):
        import cupy as cp; self.cp = cp
        src = open(f'{H}/isdk.c').read()
        self.k = cp.RawKernel(src, 'isd_batch', options=('-D__CUDACC__=1',) if False else ())
    def run(self, A, N, allowed, weight, need, maxrank, nthreads, tid0=0, seed=1, outcap=1 << 22, block=128):
        cp = self.cp
        if not hasattr(self, 'dev') or self.dev[0] is not A:
            self.dev = (A, {k: cp.asarray(v) for k, v in A.items()})
        d = self.dev[1]
        out = cp.zeros(outcap, cp.int32); pos = cp.zeros(1, cp.int32); st = cp.zeros(8, cp.int32)
        al = cp.asarray(np.asarray(allowed, np.int32)); wt = cp.asarray(np.asarray(weight, np.float32))
        grid = (nthreads + block - 1) // block
        self.k((grid,), (block,), (np.int32(nthreads), np.uint64(tid0), np.int32(N), d['rows'], d['vstart'], d['vcount'], d['vreal'],
                                   d['rstart'], d['rcnt'], d['rv'], np.int32(len(A['rcnt'])), al, wt, np.int32(need), np.int32(maxrank),
                                   np.uint64(seed), out, np.int32(outcap), pos, st))
        p = int(pos.get()[0]); o = out[:min(p, outcap)].get()
        return parse_out(o, p), st.get()
