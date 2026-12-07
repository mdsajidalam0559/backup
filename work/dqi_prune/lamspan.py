import numpy as np, sys
from fail_ana import shot, analyze, mul, inv
from spantest import load
rng = np.random.default_rng(123)
pats = []
k0, p0, v0 = shot('runs/big3.meta', 79, 542); pats.append((p0, v0))
for i in range(2047):
    p = rng.choice(4095, 34, replace=False); v = rng.integers(1, 4096, 34); pats.append((p, v))
LAM = []; LAMM = []; SYN = []
for p, v in pats:
    r = analyze(34, p, v); lam = r['lam']; LAM.append(lam)
    li = inv(lam[34]); LAMM.append([mul(c, li) for c in lam]); SYN.append(r['syn'])
LAM = np.array(LAM); LAMM = np.array(LAMM); SYN = np.array(SYN)
Ts = [int(x) for x in sys.argv[2:]]
S = load(sys.argv[1], len(Ts))
def basis(M):
    A = M.astype(bool).copy(); piv = []; bas = []
    for r in A:
        r = r.copy()
        for p_, b_ in zip(piv, bas):
            if r[p_]: r ^= b_
        nz = np.flatnonzero(r)
        if len(nz): piv.append(nz[0]); bas.append(r)
    return piv, bas
def inspan(piv, bas, v):
    r = v.astype(bool).copy()
    for p_, b_ in zip(piv, bas):
        if r[p_]: r ^= b_
    return not r.any()
for i, T in enumerate(Ts):
    W = np.concatenate([S[i], np.ones((1, 2048), np.uint8)], 0)[:, 1:]  # exclude target column
    piv, bas = basis(W)
    out = {}
    for nm, arr in (('lam', LAM), ('lam_monic', LAMM), ('syn', SYN)):
        cnt = 0; tot = 0
        for j in range(0, arr.shape[1], 3):
            for b in range(12):
                tot += 1; cnt += inspan(piv, bas, ((arr[1:, j] >> b) & 1).astype(np.uint8))
        out[nm] = f'{cnt}/{tot}'
    print(T, out, flush=True)
