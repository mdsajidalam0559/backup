"""Parity checks H_j (rows over the 93-dim (f bank 77, g low 16) space) such that truth(f,g) is in loader j's free
linear span iff H_j @ (f,g) = 0.  Saved to checks.npz."""
import sys, pickle, numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/word_descent')
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/solver')
from gf import rank, nullspace
from emit30 import read_loader, word_bits, BANK, LOW
from win0 import span_info
from lin0 import L30, features
ST = '/home/sajid/Work/google_quantum_ai/work/v24/stage/dfthcsos'
W = np.load(ST + '/submission.npz')['angle_words'].astype(np.int64)
T = np.concatenate([np.array([(BANK == h) for h in range(77)]), np.array([(LOW == l) for l in range(16)])]).astype(np.uint8)  # 93 x NV
out = {}
for j in range(1, 15):
    if isinstance(L30[j], bytes):
        hdr, ops, sel, wq = read_loader(f'{ST}/angle_k_{j}.kmb')
        rel, finvals, finq, fin = span_info(L30[j], sel, wq, word_bits(W, j - 1))
        cols = np.array([v for (_, _, v) in rel] + [finvals[q] for q in finq] + [np.ones(1219, bool)], np.uint8)
    else:
        cols = features(L30[j])[0].astype(np.uint8)
    # x in 93-space allowed iff T^T x in rowspan(cols).  Basis of allowed: nullspace of [T^T | cols^T] projected on x part.
    Mx = np.concatenate([T.T, cols.T], 1)          # NV x (93 + nc)
    N = nullspace(Mx)                               # combos with T^T x + cols^T y = 0
    Ax = N[:, :93]
    ra = rank(Ax)
    H = nullspace(Ax)                               # checks: H x = 0 for all allowed x
    out[str(j)] = H
    print(j, 'allowed dim', ra, 'checks', len(H), 'f-only checks', int(sum(1 for h in H if not h[77:].any())))
np.savez('/home/sajid/Work/google_quantum_ai/work/word_descent/checks.npz', **out)
