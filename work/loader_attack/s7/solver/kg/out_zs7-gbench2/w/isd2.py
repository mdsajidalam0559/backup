"""Host side of isd2.c (two-level ISD)."""
import numpy as np, ctypes, os, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from isdk import VB, pack, reduce_cols
I = ctypes.c_int
def P(a, t): return a.ctypes.data_as(ctypes.POINTER(t))
class Lib:
    def __init__(self):
        so = f'{H}/libisd2.so'
        if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(f'{H}/isd2.c'):
            assert os.system(f'gcc -O2 -shared -fPIC -o {so} {H}/isd2.c') == 0
        self.lib = ctypes.CDLL(so)
class Engine:
    def __init__(self, vb, gpu=False):
        self.vb = vb; self.A = vb.arrays(); self.N = vb.N; self.L = Lib(); self.gpu = gpu
        self.real = self.A['vreal']; self.nv = len(self.real)
        if gpu:
            import cupy as cp; self.cp = cp
            self.k = cp.RawKernel(open(f'{H}/isd2.c').read(), 'pair_trials')
    def base(self, rng, allowed_real, weight, forced=(), maxD0=63):
        """pick base virtuals: forced reals first then weighted random reals, one random virtual each, until D0 <= maxD0"""
        A = self.A; reals = [r for r in range(len(A['rcnt'])) if allowed_real[r] and A['rcnt'][r] > 0]
        key = {r: (-1e9 if r in forced else -np.log(rng.random() + 1e-300) / weight[r]) for r in reals}
        order = sorted(reals, key=lambda r: key[r]); base = []; e = 0
        for r in order:
            if self.N - e <= maxD0: break
            v = A['rv'][A['rstart'][r] + rng.integers(A['rcnt'][r])]; base.append(int(v)); e += int(A['vcount'][v])
        breal = set(int(self.real[v]) for v in base)
        cand = [v for v in range(self.nv) if allowed_real[self.real[v]] and int(self.real[v]) not in breal]
        return base, cand
    def reduce(self, base, cand, maxD0=63):
        A = self.A; base = np.array(base, np.int32); cand = np.array(cand, np.int32)
        tot = int(A['vcount'][cand].sum()); out = np.zeros(tot, np.uint64); st = np.zeros(len(cand), np.int32); cn = np.zeros(len(cand), np.int32)
        D0 = self.L.lib.base_reduce(I(self.N), P(A['rows'], ctypes.c_uint64), P(A['vstart'], I), P(A['vcount'], I), P(base, I), I(len(base)),
                                    P(cand, I), I(len(cand)), P(out, ctypes.c_uint64), P(st, I), P(cn, I), I(maxD0))
        return D0, out[:int(st[-1] + cn[-1]) if len(cand) else 0], st, cn
    def run_bases(self, bases, need, max_pairs=None, rng=None, pair_ok=None, outcap=1 << 22):
        """bases: list of (base, cand, D0, rows64, st, cn). returns groups as lists of virtual ids"""
        cb0, cbn, creal, cst, ccn, rows, D0s, trials = [], [], [], [], [], [], [], []
        off_c = 0; off_r = 0
        for bi, (base, cand, D0, r64, st, cn) in enumerate(bases):
            cb0.append(off_c); cbn.append(len(cand)); creal += [int(self.real[v]) for v in cand]
            cst += list(st + off_r); ccn += list(cn); rows.append(r64); D0s.append(D0)
            cr = [int(self.real[v]) for v in cand]
            el = [i for i, v in enumerate(cand) if pair_ok is None or pair_ok[v]]
            pr = [(i, j) for a, i in enumerate(el) for j in el[a + 1:] if cr[i] != cr[j]]
            if max_pairs and len(pr) > max_pairs: pr = [pr[x] for x in rng.choice(len(pr), max_pairs, replace=False)]
            trials += [(bi, i, j) for i, j in pr]
            off_c += len(cand); off_r += len(r64)
        arr = lambda x, t=np.int32: np.ascontiguousarray(np.array(x, t))
        cb0, cbn, creal, cst, ccn, D0s = map(arr, (cb0, cbn, creal, cst, ccn, D0s)); trials = arr(trials).reshape(-1)
        rows = np.ascontiguousarray(np.concatenate(rows).astype(np.uint64)); ntr = len(trials) // 3
        if self.gpu:
            cp = self.cp; d = [cp.asarray(x) for x in (trials, cb0, cbn, creal, cst, ccn, rows, D0s)]
            out = cp.zeros(outcap, cp.int32); pos = cp.zeros(1, cp.int32); stt = cp.zeros(8, cp.int32)
            blk = 128; self.k(((ntr + blk - 1) // blk,), (blk,), (np.int32(ntr), *d[:7], d[7], np.int32(need), out, np.int32(outcap), pos, stt))
            p = int(pos.get()[0]); o = out[:min(p, outcap)].get(); stt = stt.get()
        else:
            out = np.zeros(outcap, np.int32); pos = np.zeros(1, np.int32); stt = np.zeros(8, np.int32)
            self.L.lib.pair_trials(I(ntr), P(trials, I), P(cb0, I), P(cbn, I), P(creal, I), P(cst, I), P(ccn, I), P(rows, ctypes.c_uint64),
                                   P(D0s, I), I(need), P(out, I), I(outcap), P(pos, I), P(stt, I))
            p = int(pos[0]); o = out
        groups = []; i = 0; p = min(p, outcap)
        while i < p:
            nd = o[i]
            if nd <= 0 or i + 4 + nd > p: break
            b, li, lj = o[i + 1], o[i + 2], o[i + 3]; base, cand = bases[b][0], bases[b][1]
            groups.append(sorted(set(base + [cand[li], cand[lj]] + [cand[x] for x in o[i + 4:i + 4 + nd]]))); i += 4 + nd
        return groups, stt, ntr
