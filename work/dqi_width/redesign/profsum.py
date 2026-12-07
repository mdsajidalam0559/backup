import sys, numpy as np
for name in sys.argv[1:]:
    w = np.fromfile(f'wp_{name}.u16', dtype=np.uint16)
    mx = int(w.max()); n = len(w)
    print(f'== {name}: ops {n}, max live {mx}; ops at >= max-k:', {k: int((w >= mx - k).sum()) for k in [0, 1, 2, 5, 10, 20]})
    B = 50
    edges = np.linspace(0, n, B + 1).astype(int)
    print(' '.join(f'{int(w[a:b].max())}' for a, b in zip(edges[:-1], edges[1:])))
