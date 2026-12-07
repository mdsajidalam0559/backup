"""Derive the exact symplectic decomposition of q631's stored value (T0=35.3M quadratic form from ltrack3) and its
sampled representation over the wires at t_r=42,890,000. Output q631_plan.json."""
import numpy as np, json
NQ, W = 900, 32
raw = np.fromfile('bm_631.bin', dtype=np.uint8)
w, nr = np.frombuffer(raw[:8], dtype=np.int32); pos = 8 + nr * 120
lf = np.unpackbits(np.frombuffer(raw[pos:pos + 120], dtype=np.uint8), bitorder='little')[:901].astype(np.uint8); pos += 120
Bm = np.unpackbits(np.frombuffer(raw[pos:pos + 901 * 120], dtype=np.uint8).reshape(901, 120), axis=1, bitorder='little')[:, :901].astype(np.uint8)
assert (Bm == Bm.T).all() and not Bm.diagonal().any() and not Bm[0].any()
B = Bm.copy(); lam = lf.copy(); pairs = []
while B.any():
    i, j = map(int, np.argwhere(B)[0])
    u = B[j].copy(); u[i] = 1; u[j] = 0
    v = B[i].copy(); v[j] = 1; v[i] = 0
    # remove i,j components appropriately: u = e_i + sum_{k not in {i,j}} B_jk e_k ; v = e_j + sum_{k not in {i,j}} B_ik e_k
    BP = (np.outer(u, v) ^ np.outer(v, u)) & 1; np.fill_diagonal(BP, 0)
    B ^= BP; lam ^= (u & v); pairs.append((u, v))
print('pairs', len(pairs))
d = np.fromfile('dump_q631.bin', dtype=np.uint64).reshape(-1, 1 + NQ * W); T = d[:, 0]; S = d[:, 1:].reshape(-1, NQ, W)
bits = lambda M: np.unpackbits(M.view(np.uint8), axis=-1, bitorder='little').astype(np.uint8)
X0 = bits(S[0]); X42 = bits(S[1]); Xr = bits(S[2]); ns = X0.shape[1]
A0 = np.vstack([np.ones((1, ns), np.uint8), X0])  # atoms: 0 const, 1+q
ev = lambda vec: (vec.astype(np.int64) @ A0.astype(np.int64)) & 1
Qv = ev(lam).copy()
for u, v in pairs: Qv ^= ev(u) & ev(v)
print('Q(T0) == q631@42.0M on all shots:', bool((Qv == X42[631]).all()))
# representation over wires at t_r excluding 631: rows const + wires
cols = [None] + [q for q in range(NQ) if q != 631]
M = np.vstack([np.ones((1, ns), np.uint8)] + [Xr[q][None] for q in range(NQ) if q != 631])
targets = [lam] + [x for p in pairs for x in p]
Tv = np.array([ev(t) for t in targets], dtype=np.uint8)
# solve x^T M = target: Gaussian elimination on columns (shots) with augment
n = M.shape[0]; Aug = np.hstack([M, np.eye(n, dtype=np.uint8)])
piv_rows = []; r = 0; Ared = Aug.copy(); pc = []
for c in range(ns):
    rows = np.flatnonzero(Ared[r:, c]) + r if r < n else []
    if len(rows) == 0: continue
    p = rows[0]; Ared[[r, p]] = Ared[[p, r]]
    o = np.flatnonzero(Ared[:, c]); o = o[o != r]; Ared[o] ^= Ared[r]; pc.append(c); r += 1
    if r == n: break
rank = r; print('rank of t_r rows', rank, 'of', n)
reps = []
for t in Tv:
    t = t.copy(); comb = np.zeros(n, np.uint8)
    for i, c in enumerate(pc):
        if t[c]: t ^= Ared[i, :ns]; comb ^= Ared[i, ns:]
    assert not t.any(), 'target not in span'
    reps.append(comb)
reps = np.array(reps)
def tolist(comb): return {'const': int(comb[0]), 'wires': [cols[k] for k in np.flatnonzero(comb[1:]) + 1]}
plan = {'t_r': 42890000, 'lambda': tolist(reps[0]), 'pairs': [[tolist(reps[1 + 2 * i]), tolist(reps[2 + 2 * i])] for i in range(len(pairs))]}
json.dump(plan, open('q631_plan.json', 'w'))
print('lambda support', len(plan['lambda']['wires']), 'pair supports', [(len(a['wires']), len(b['wires'])) for a, b in plan['pairs']][:6])
