"""Width profile (live = 900 - #ANF-zero-idle intervals covering op) from an anf .iv file. Prints per-bin max/min live and
number of ops at >= thresholds."""
import sys, numpy as np
iv = np.fromfile(sys.argv[1], dtype=np.dtype([('q', '<u4'), ('s', '<u8'), ('e', '<u8')]))
NQ = int(sys.argv[2]); NOPS = int(sys.argv[3]); BIN = int(sys.argv[4]) if len(sys.argv) > 4 else 1000000
iv = iv[iv['e'] > iv['s']]
t = np.concatenate([iv['s'], iv['e']]).astype(np.int64); d = np.concatenate([np.ones(len(iv), np.int64), -np.ones(len(iv), np.int64)])
o = np.argsort(t, kind='stable'); t, d = t[o], d[o]
ut, idx = np.unique(t, return_index=True); free = np.cumsum(np.add.reduceat(d, idx))
ends = np.append(ut[1:], NOPS); live = NQ - free
segs = [(0, int(ut[0]), NQ)] + [(int(a), int(b), int(l)) for a, b, l in zip(ut, ends, live) if b > a]
S = np.array(segs, dtype=np.int64)
for th in [900, 899, 895, 890, 885, 880, 870, 860]:
    print('ops with live >=', th, int(((S[:, 1] - S[:, 0]) * (S[:, 2] >= th)).sum()))
for b0 in range(0, NOPS, BIN):
    m = (S[:, 1] > b0) & (S[:, 0] < b0 + BIN)
    if m.any(): print(f'{b0/1e6:6.1f}M max {S[m,2].max()} min {S[m,2].min()}')
np.save(sys.argv[5] if len(sys.argv) > 5 else 'widthsegs.npy', S)
