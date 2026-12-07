import numpy as np, sys
z = np.load('kwidth_res.npz'); r0 = z['k0']; r1 = z['kge1']; step = int(sys.argv[1])
for a in range(0, len(r0), step):
    print(f'{a:6d} k0max {r0[a:a+step].max()} ops@35 {(r0[a:a+step]==35).sum():4d} | k>=1 ops@39 {(r1[a:a+step]==39).sum():4d}')
