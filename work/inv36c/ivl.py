"""ivl.py -- busy intervals per wire from wm_c.npz; classify peak op-times by number of short-lived wires."""
import sys, numpy as np
from sim75 import parse
d = np.load('wm_c.npz'); busy = d['busy']; N = len(busy)
bits = ((busy[:, None] >> np.arange(37, dtype=np.uint64)) & np.uint64(1)).astype(bool)  # N x 37
w = bits.sum(1)
L = int(sys.argv[1]) if len(sys.argv) > 1 else 400
ivlen = np.zeros((N, 37), np.int32)
ivs = []
for q in range(37):
    b = bits[:, q]; i = 0
    while i < N:
        if b[i]:
            j = i
            while j < N and b[j]: j += 1
            ivlen[i:j, q] = j - i; ivs.append((i, j, q)); i = j
        else: i += 1
np.save('ivlen.npy', ivlen)
pk = np.where(w == 37)[0]
short = ((ivlen < L) & bits).sum(1)
lng = ((ivlen >= L) & bits).sum(1)
print('peak op-times', len(pk))
for a in range(0, N, 2000):
    sel = pk[(pk >= a) & (pk < a + 2000)]
    if len(sel) == 0: continue
    print('%6d-%6d peaks %5d  long-lived at peak: min %d max %d | short: hist %s' % (a, a+2000, len(sel), lng[sel].min(), lng[sel].max(), np.bincount(short[sel]).tolist()))
