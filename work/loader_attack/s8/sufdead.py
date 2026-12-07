import sys, pickle, numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7')
from lib7 import *
V22 = '/home/sajid/Work/google_quantum_ai/work/v22/stage/dfthcsos/submission.npz'
Z = load_npz(V22); dead = dead_mask(Z)   # NV x 75
L = pickle.load(open('gp29_desc.pkl', 'rb'))
D3 = dead.reshape(NV, 15, 5)   # addr, batch, slot
# suffix-dead: dead in batches k..14 at same slot
suf = np.zeros_like(D3)
acc = np.ones((NV, 5), bool)
for k in range(14, -1, -1):
    acc = acc & D3[:, k]; suf[:, k] = acc
print('total dead', dead.sum(), 'suffix-dead cells per batch', suf.sum((0, 2)))
for k in sorted(L):
    if isinstance(L[k], bytes): continue
    cols = L[k]['cols']
    s = {rho: (int(suf[LOW == rho, k].any(1).sum()), int(suf[LOW == rho, k].sum())) for rho in cols}
    allc = [int(suf[LOW == l, k].any(1).sum()) for l in range(16)]
    print(k, 'cols', cols, 'suffix-dead banks/cells in cols', s, ' per column banks:', allc)
