# Session 7 helpers: goodpjw2008-format loader descriptions (Apache-2.0 credit: goodpjw2008, "QCC | Shorter Chemistry Loaders")
import numpy as np, pickle
NV = 1219; ADDR = np.arange(NV); BANK, LOW = ADDR >> 4, ADDR & 15
STAGE = '/home/sajid/Work/google_quantum_ai/work/v18/stage/dfthcsos'
LOW_ANDS = [((2,), 3), ((0, 1), 2), ((0, 1), 3), ((0, 2), 3), ((1, 2), 3), ((0, 1, 2), 3)]
QUADS = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3)]

def load_npz(path=STAGE + '/submission.npz'):
    z = np.load(path); return {k: z[k] for k in z.files}
def words(path=STAGE + '/submission.npz'): return np.load(path)['angle_words'].astype(np.int64)
def wbits(W, k):   # 30 x NV : slot j bit i at 6j+i (bits 0..5)
    if k < 0: return np.zeros((30, NV), bool)
    return np.stack([((W[:, 5 * k + j] >> i) & 1).astype(bool) for j in range(5) for i in range(6)])
def Dk(W, k): return wbits(W, k) ^ wbits(W, k - 1)

def amp(Z):
    W = Z['angle_words']; A = np.zeros((NV, 75)); vec = np.zeros((NV, 76)); vec[:, 0] = 1.0
    for r, (p, c) in enumerate(Z['tree_edges']):
        A[:, r] = np.abs(vec[:, p]); th = np.pi * W[:, r] / 64; pv, cv = vec[:, p].copy(), vec[:, c].copy()
        vec[:, p] = np.cos(th) * pv - np.sin(th) * cv; vec[:, c] = np.sin(th) * pv + np.cos(th) * cv
    return A
def dead_mask(Z): return amp(Z) < 1e-9          # NV x 75

def bankfun(b77):  # 77-vector over banks -> NV truth table
    return np.asarray(b77, bool)[BANK]

def features(P):
    """truth tables (nf x NV) in goodpjw's feature order; also returns bank parts list (gens)"""
    swap = P['early'] > 0; nb, nmix = (66, 9) if swap else (68, 8)
    F = [np.ones(NV, bool)] + [((ADDR >> i) & 1).astype(bool) for i in range(11)]
    F += [(((LOW >> x) & 1) & ((LOW >> y) & 1)).astype(bool) for x, y in QUADS]
    gens = [np.array([(h >> i) & 1 for h in range(77)], bool) for i in range(7)]
    def pair(row):
        u = np.zeros(77, bool); v = np.zeros(77, bool)
        for i in row[:3]:
            if i < 255: u ^= gens[i]
        for i in row[3:]:
            if i < 255: v ^= gens[i]
        return u, v
    for row in P['ands'][:nb]:
        u, v = pair(row); gens.append(u & v); F.append(bankfun(u & v))
    if swap:
        for r in (66, 67):
            u, v = pair(P['ands'][r]); F.append(bankfun(u & v))
    lb = [((LOW >> i) & 1).astype(bool) for i in range(4)]
    for s, t in LOW_ANDS:
        u = np.ones(NV, bool)
        for x in s: u &= lb[x]
        F.append(u & lb[t])
    for g in range(nmix):
        F.append((LOW == P['cols'][0 if g < nmix - 4 else 1]) & bankfun(P['B'][g]))
    return np.array(F), gens

def ops_of(P):
    F, _ = features(P); F8 = F.astype(np.uint8)
    U = (P['U'].astype(np.uint8) @ F8) & 1; V = (P['V'].astype(np.uint8) @ F8) & 1
    return F, U.astype(bool), V.astype(bool)

def reconstruct(P):
    F, U, V = ops_of(P)
    prod = (U & V).astype(np.uint8)
    out = (P['M'].T.astype(np.uint8) @ prod) & 1
    out ^= (P['R'].astype(np.uint8) @ F.astype(np.uint8)) & 1
    return out.astype(bool)
def gp_desc(): return pickle.load(open('/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/gp_desc.pkl', 'rb'))
