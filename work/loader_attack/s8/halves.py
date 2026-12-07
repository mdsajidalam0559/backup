import sys, pickle, numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7'); sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/solver')
from lib7 import *
from spc import extract
from gf import rank, nullspace
V22 = '/home/sajid/Work/google_quantum_ai/work/v22/stage/dfthcsos/submission.npz'
Z = load_npz(V22); W = Z['angle_words'].astype(np.int64)
L = pickle.load(open('gp29_desc.pkl', 'rb'))
OUT = [o for o in range(30)]
def analyze(k):
    P = L[k]; E = extract(P, W, k); norm = E['norm']; l0 = E['l0']; cols = E['cols']
    nl = [l for l in norm if l != l0]   # 13 relative columns
    # target: D on normal columns, mixed part relative: T[o, h, l] = D(h,l)-D(h,l0)-D(0,l)+D(0,l0)  (banks 0..75)
    D = E['D'].astype(np.int64); X = np.zeros((30, 77, 16), np.int64); X[:, BANK, LOW] = D
    T = np.zeros((30, 76, 13), np.int64)
    for i, l in enumerate(nl): T[:, :, i] = (X[:, :76, l] ^ X[:, :76, l0] ^ X[:, 0:1, l] ^ X[:, 0:1, l0]) & 1
    Cv = T.transpose(1, 0, 2).reshape(76, -1)   # bank columns
    pv = []; lab = []
    for n, p in enumerate(E['prods']):
        for s in ('u', 'v'):
            q = p[s]['q'][nl]
            if q.any(): pv.append(np.kron(p['m'], q) & 1); lab.append((n, s, p['kind']))
    pv = np.array(pv, np.uint8)
    rV = rank(pv); rVC = rank(np.vstack([pv, Cv])); print(k, 'pairvecs', len(pv), 'rank', rV, 'rank with C', rVC, 'dimC', rank(Cv))
    halves = [n for n, p in enumerate(E['prods']) if p['kind'] == 'half']
    for hn in halves:
        idx = [i for i, t in enumerate(lab) if t[0] != hn]
        print('  drop half', hn, 'rank(V-half)', rank(pv[idx]), 'C inside?', rank(np.vstack([pv[idx], Cv])) == rank(pv[idx]))
    # which special column each half/tail side corrects: sigma pattern on columns
    for n, p in enumerate(E['prods']):
        if p['kind'] == 'reg': continue
        info = []
        for s in ('u', 'v'):
            for rho in cols:
                sg = p[s]['sig'][rho]; info.append((s, rho, int((sg[:76] == 1).sum())))
        print('  ', n, p['kind'], 'qnorm u/v', p['u']['q'][nl].any(), p['v']['q'][nl].any(), info)
for k in map(int, sys.argv[1:]): analyze(k)
