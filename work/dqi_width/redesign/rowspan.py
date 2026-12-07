"""For each loop-idle value v (rows_353.bin: T0=35.3M quadratic form, factor rows R and linear part lf), find checkpoints
(dump_rev.bin) where all factor rows (and lf) are in the sampled GF(2) span of the current wires."""
import numpy as np, sys
NQ, W = 900, 32
d = np.fromfile('dump_rev.bin', dtype=np.uint64).reshape(-1, 1 + NQ * W)
T = d[:, 0].astype(np.int64); S = d[:, 1:].reshape(-1, NQ, W)
X0 = S[0]; assert T[0] == 35300000
raw = np.fromfile('rows_353.bin', dtype=np.uint8); pos = 0; vals = []
while pos < len(raw):
    w, nr = np.frombuffer(raw[pos:pos + 8], dtype=np.int32); pos += 8
    R = np.frombuffer(raw[pos:pos + nr * 120], dtype=np.uint64).reshape(nr, 15); pos += nr * 120
    lf = np.frombuffer(raw[pos:pos + 120], dtype=np.uint64); pos += 120
    vals.append((int(w), R, lf))
def evalrow(r):
    bits = np.unpackbits(r.view(np.uint8), bitorder='little')[:901]
    v = np.zeros(W, np.uint64)
    if bits[0]: v ^= np.uint64(0xFFFFFFFFFFFFFFFF)
    for q in np.flatnonzero(bits[1:]): v ^= X0[q]
    return v
V = [(w, np.array([evalrow(r) for r in R]), evalrow(lf)) for w, R, lf in vals]
def basis(M):
    M = M.copy(); piv = []; rows = []
    for r in M:
        for (pw, pb), pr in zip(piv, rows):
            if (r[pw] >> np.uint64(pb)) & np.uint64(1): r ^= pr
        nz = np.flatnonzero(r)
        if len(nz):
            pw = nz[0]; pb = int(np.uint64(r[pw]) & -np.uint64(r[pw])).bit_length() - 1
            piv.append((pw, pb)); rows.append(r)
    return piv, rows
def inspan(piv, rows, v):
    v = v.copy()
    for (pw, pb), pr in zip(piv, rows):
        if (v[pw] >> np.uint64(pb)) & np.uint64(1): v ^= pr
    return not v.any()
res = {w: [] for w, _, _ in V}
step = int(sys.argv[1]) if len(sys.argv) > 1 else 1
for i in range(1, len(T), step):
    M = np.vstack([np.full((1, W), 0xFFFFFFFFFFFFFFFF, np.uint64), S[i]])
    piv, rows = basis(M)
    line = []
    for w, Rv, lv in V:
        ok = sum(inspan(piv, rows, r) for r in Rv)
        res[w].append(ok)
        line.append(ok)
    print(T[i], len(piv), 'rows-in-span per value:', ' '.join(map(str, line)), flush=True)
