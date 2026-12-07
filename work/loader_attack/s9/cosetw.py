import pickle, numpy as np, decode9 as d, itertools
L = pickle.load(open('desc44.pkl', 'rb'))
for k in sorted(L):
    P = L[k]; nc = [l for l in range(16) if l not in P['cols']]
    b1 = np.array([P['D'][7*j+1] for j in range(5)]).astype(np.uint8)        # 5 x NV bit-1 of each slot
    res = []
    for cbits in itertools.product([0,1], repeat=5):
        if sum(cbits) in (0,): continue
        f = (np.array(cbits)[:, None] & b1).sum(0) & 1
        G = f[:76*16].reshape(76,16)[:, nc]                                # 76 x 13
        best = None
        for ymask in range(1 << (len(nc)-1)):
            y = np.array([0] + [(ymask >> i) & 1 for i in range(len(nc)-1)], np.uint8)
            X = G ^ y[None, :]
            ones = X.sum(1); w = np.minimum(ones, len(nc) - ones).sum()
            if best is None or w < best[0]: best = (w, ymask)
        res.append((best[0], cbits))
    res.sort()
    print(f'k{k}: best sub-sums (mismatch addresses on 76x13 normal grid):', res[:6])
