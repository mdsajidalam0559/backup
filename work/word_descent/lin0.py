"""Bit-0 linear-rest edits for goodpjw-format (non-window) loaders."""
import sys, pickle, numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7')
from lib7 import features, reconstruct, Dk, BANK, LOW, NV
L30 = pickle.load(open('/home/sajid/Work/google_quantum_ai/work/word_descent/gp30_desc.pkl', 'rb'))

def gf2_solve(A, b):
    """solve A x = b over GF(2); A (m,n) uint8, b (m,). returns x or None"""
    A = A.copy() % 2; b = b.copy() % 2; m, n = A.shape
    M = np.concatenate([A, b[:, None]], 1).astype(np.uint8)
    piv = []; r = 0
    for c in range(n):
        p = np.nonzero(M[r:, c])[0]
        if len(p) == 0: continue
        p = p[0] + r; M[[r, p]] = M[[p, r]]
        nz = np.nonzero(M[:, c])[0]; nz = nz[nz != r]; M[nz] ^= M[r]
        piv.append(c); r += 1
        if r == m: break
    if M[r:, n].any(): return None
    x = np.zeros(n, np.uint8)
    for i, c in enumerate(piv): x[c] = M[i, n]
    return x

def edit_R(P, deltas):
    """deltas: {slot j: NV bool vector} -> new P with R rows 6j updated (bit-0 outputs)."""
    F, _ = features(P); F8 = F.astype(np.uint8)
    Q = dict(P); R = P['R'].copy()
    for j, d in deltas.items():
        c = gf2_solve(F8.T, d.astype(np.uint8))
        assert c is not None, f'delta of slot {j} not in feature span'
        R[6 * j] ^= c[:R.shape[1]]
    Q['R'] = R
    return Q
