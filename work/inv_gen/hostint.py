import numpy as np, sys
z = np.load(sys.argv[1]); read, const = z['read'], z['const']; n, nq = read.shape
lo, hi = int(sys.argv[2]), int(sys.argv[3])  # peak region to cover
flags = {23, 24, 34, 35}
ints = []
for q in range(0, nq):
    if q in flags: continue
    rs = np.flatnonzero(read[:, q]); bounds = np.r_[-1, rs, n]
    for a, b in zip(bounds[:-1], bounds[1:]):
        # no read in (a, b); decode at t2 = b-1 requires const at b-1
        t1, t2 = a + 1, b - 1
        if t2 - t1 < 100: continue
        if const[t2, q]:
            ints.append((t2 - t1, q, t1, t2))
ints.sort(reverse=True)
for L, q, t1, t2 in ints[:40]:
    print(f'q{q}: [{t1},{t2}] len {L}')
# greedy cover of [lo,hi] with intervals (hops)
