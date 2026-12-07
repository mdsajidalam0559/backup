import sys, numpy as np
from sim75 import parse, op_text
h, ops = parse('base_c.kmx'); d = np.load('wm_c.npz'); busy = d['busy']
w = np.array([bin(int(b)).count('1') for b in busy])
runs = []; i = 0; N = len(w)
while i < N:
    if w[i] == 37:
        j = i
        while j < N and w[j] == 37: j += 1
        runs.append((i, j)); i = j
    else: i += 1
np.save('runs.npy', np.array(runs))
print('runs', len(runs))
lo, hi = int(sys.argv[1]), int(sys.argv[2])
for a, b in runs:
    if lo <= a < hi:
        nb = int(busy[a]) & ~int(busy[a-1])  # wire that became busy
        cb = int(busy[b-1]) & ~int(busy[b]) if b < N else 0
        print('%6d-%6d len %4d open %-28s [w%s] close %-28s [w%s]' % (a, b, b-a, op_text(ops[a]), ','.join(str(q) for q in range(37) if nb>>q&1), op_text(ops[b]) if b<N else '', ','.join(str(q) for q in range(37) if cb>>q&1)))
