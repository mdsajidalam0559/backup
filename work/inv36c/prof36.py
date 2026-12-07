import sys, numpy as np
from sim75 import parse
h, ops = parse('base_c.kmx'); d = np.load('wm_c.npz'); busy = d['busy']; tof = d['tof']
w = np.array([bin(int(b)).count('1') for b in busy])
B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
for a in range(0, len(ops), B):
    b = min(a + B, len(ops)); ww = w[a:b]
    # wires busy throughout block
    allb = np.bitwise_and.reduce(busy[a:b]); n_all = bin(int(allb)).count('1')
    print('%6d-%6d tof %4d  width min %2d max %2d  @37 %4d @36 %4d  always-busy %2d' % (a, b, tof[b-1]-(tof[a-1] if a else 0), ww.min(), ww.max(), (ww==37).sum(), (ww==36).sum(), n_all))
