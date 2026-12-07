import sys, pickle, numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7')
from lib7 import *
from spc import extract
from collections import Counter
V22 = '/home/sajid/Work/google_quantum_ai/work/v22/stage/dfthcsos/submission.npz'
Z = load_npz(V22); W = Z['angle_words'].astype(np.int64); dead = dead_mask(Z)
L = pickle.load(open('/home/sajid/Work/google_quantum_ai/work/loader_attack/s8/gp29_desc.pkl', 'rb'))
for k in sorted(L):
    if isinstance(L[k], bytes): continue
    P = L[k]; ok = np.array_equal(reconstruct(P), Dk(W, k))
    E = extract(P, W, k); kinds = [p['kind'] for p in E['prods']]
    c = Counter(kinds)
    # dead words of batch k / k-1 by column
    dk = dead[:, 5 * k:5 * k + 5].any(1); dkm = dead[:, 5 * (k - 1):5 * k].any(1)
    cols = P['cols']
    dc = {rho: (int(dk[LOW == rho].sum()), int(dkm[LOW == rho].sum())) for rho in cols}
    print(k, 'recon', ok, 'nP', len(P['U']), 'T', 82 + len(P['U']), dict(c), 'tails at', [i for i, x in enumerate(kinds) if x == 'tail'], 'halves', [i for i, x in enumerate(kinds) if x == 'half'], 'cols', cols, 'dead(k,k-1) in cols', dc)
