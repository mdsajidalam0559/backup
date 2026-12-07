import numpy as np, sys
AL = np.fromfile('sim/antilog.bin', dtype=np.int32); LG = np.zeros(4096, np.int64); LG[AL] = np.arange(4095)
def mul(a, b): return 0 if a == 0 or b == 0 else int(AL[(LG[a] + LG[b]) % 4095])
def inv(a): return int(AL[(-LG[a]) % 4095])
def pw(e): return int(AL[e % 4095])
def shot(meta, bt, s, S=2048):
    mb = S * 141; blk = np.memmap(meta, dtype=np.uint8, mode='r', offset=bt * mb, shape=(mb,))
    k = int(blk[s]); pos = np.frombuffer(blk[S:S + S * 70].tobytes(), np.int16).reshape(S, 35)[s, :k].astype(int)
    val = np.frombuffer(blk[S + S * 70:].tobytes(), np.int16).reshape(S, 35)[s, :k].astype(int)
    return k, pos, val
def polymul(p, q):
    r = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q): r[i + j] ^= mul(a, b)
    return r
def analyze(k, pos, val):
    X = [pw(p) for p in pos]
    lam = [1]
    for x in X: lam = polymul(lam, [1, x])   # prod (1 + X x)
    syn = []
    for i in range(1, 71):
        s = 0
        for p, v in zip(pos, val): s ^= mul(v, pw(i * p))
        syn.append(s)
    # BM
    C = [1]; B = [1]; L = 0; m = 1; b = 1; disc = []
    for n in range(70):
        d = syn[n]
        for i in range(1, L + 1): d ^= mul(C[i] if i < len(C) else 0, syn[n - i])
        disc.append(d)
        if d == 0: m += 1; continue
        T = C[:]; coef = mul(d, inv(b))
        Bs = [0] * m + B
        C = C + [0] * max(0, len(Bs) - len(C))
        for i, bb in enumerate(Bs): C[i] ^= mul(coef, bb)
        if 2 * L <= n: L = n + 1 - L; B = T; b = d; m = 1
        else: m += 1
    return dict(k=k, lam=lam, syn=syn, disc=disc, L=L, C=C[:L + 1])
if __name__ == '__main__':
    for bt, s in [(79, 542), (245, 957), (305, 747)]:
        k, pos, val = shot('runs/big3.meta', bt, s)
        r = analyze(k, pos, val)
        zl = [j for j, c in enumerate(r['lam']) if c == 0]
        zs = [i + 1 for i, c in enumerate(r['syn']) if c == 0]
        zd = [n for n, d in enumerate(r['disc']) if d == 0]
        print(f'batch {bt} shot {s}: k={k} BM L={r["L"]} lam==C {r["C"] == r["lam"]} zero lam coeffs {zl} zero syndromes {zs} zero discrepancies (step idx) {zd[:20]} pos0 {0 in pos} sortedpos {sorted(pos)[:5]}...{sorted(pos)[-3:]}')
