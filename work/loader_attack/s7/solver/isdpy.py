import numpy as np, ctypes, os, sys
H = os.path.dirname(os.path.abspath(__file__))
def load_lib(path=None):
    lib = ctypes.CDLL(path or f'{H}/isd.so')
    lib.isd.restype = ctypes.c_int
    return lib
def pack(R, b):
    n, N = R.shape; W = (N + 1 + 63) // 64; out = np.zeros((n, W), np.uint64)
    full = np.hstack([R, b[:, None]]).astype(np.uint64)
    for c in range(N + 1): out[:, c >> 6] |= full[:, c] << np.uint64(c & 63)
    return out, W
def run_isd(lib, R, b, bank, nb=76, allowed=None, weight=None, need_total=15, maxpiv_rank=None, iters=1000, seed=1, rank_full=None):
    n, N = R.shape; P, W = pack(R, b)
    order = np.argsort(bank, kind='stable'); assert (order == np.arange(n)).all()
    bstart = np.array([np.searchsorted(bank, h) for h in range(nb)], np.int32); bcount = np.array([(bank == h).sum() for h in range(nb)], np.int32)
    allowed = np.ones(nb, np.int32) if allowed is None else np.asarray(allowed, np.int32)
    weight = np.ones(nb) if weight is None else np.asarray(weight, np.float64)
    if maxpiv_rank is None: maxpiv_rank = rank_full - 18
    out = np.zeros(200000, np.int32); stats = np.zeros(8, np.int32)
    c = lambda a, t: a.ctypes.data_as(ctypes.POINTER(t))
    ng = lib.isd(ctypes.c_int(N), ctypes.c_int(W), c(P, ctypes.c_uint64), c(bstart, ctypes.c_int), c(bcount, ctypes.c_int), ctypes.c_int(nb),
                 c(allowed, ctypes.c_int), c(weight, ctypes.c_double), ctypes.c_int(need_total), ctypes.c_int(maxpiv_rank), ctypes.c_int(iters),
                 ctypes.c_uint64(seed), c(out, ctypes.c_int), ctypes.c_int(len(out)), c(stats, ctypes.c_int))
    groups = []; cur = []
    for x in out:
        if len(groups) == ng: break
        if x == -1: groups.append(sorted(cur)); cur = []
        else: cur.append(int(x))
    return groups, stats
