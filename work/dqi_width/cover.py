"""Greedy cover of peak ranges by idle-wire evictions (0-Toffoli: CX-uncompute at t1, CX-recompute at t2).
Inputs: peaks_anf3.npy, runs/idleseg.txt, runs/red2_*.bin (wsim records: i64 t, i32 rank, i32 depth, u64 red[16], u64 zer[16]).
An eviction (w, t1, t2): w idle on ops [t1, t2), w in sampled GF(2) span of other wires at state-before-t1 and before-t2."""
import numpy as np, glob, sys
rec = np.dtype([('t', '<i8'), ('rank', '<i4'), ('depth', '<i4'), ('red', '<u8', 16), ('zer', '<u8', 16)])
R = np.concatenate([np.fromfile(f, dtype=rec) for f in sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else 'runs/red2_*.bin'))])
R = R[np.argsort(R['t'])]
T = R['t']
Rm = np.unpackbits(R['red'].view(np.uint8), axis=1, bitorder='little')[:, :900].astype(bool)
dep = R['depth']
print('checkpoints', len(T), 'mean redundant wires', Rm.sum(1).mean(), 'with none', (Rm.sum(1) == 0).sum())
P = np.load('peaks_anf3.npy'); A, B = P[:, 0], P[:, 1]
S = np.loadtxt('runs/idleseg.txt', dtype=np.int64).reshape(-1, 5)
best = []  # (w, t1, t2, first_range, last_range)
for w, s, e, f, l in S:
    lo, hi = np.searchsorted(T, s), np.searchsorted(T, e, side='right')
    col = Rm[lo:hi, w] & (dep[lo:hi] == 0)
    if not col.any(): continue
    idx = np.flatnonzero(col)
    # all usable t1 <= a_f candidates and t2 >= b_l: keep earliest t1 and latest t2 (max reach)
    t1, t2 = T[lo + idx[0]], T[lo + idx[-1]]
    i0 = np.searchsorted(A, t1); i1 = np.searchsorted(B, t2, side='right') - 1
    i0, i1 = max(i0, f), min(i1, l)
    if i1 >= i0: best.append((w, t1, t2, i0, i1, idx, lo))
print('segments with a usable eviction', len(best))
cov = np.zeros(len(P), int)
for b in best: cov[b[3]:b[4] + 1] += 1
unc = np.flatnonzero(cov == 0)
print('ranges coverable', (cov > 0).sum(), 'of', len(P), '; uncoverable', len(unc), 'ops in uncoverable', int((B - A)[unc].sum()))
np.save('runs/uncov.npy', unc)
import pickle; pickle.dump([(int(b[0]), int(b[1]), int(b[2]), int(b[3]), int(b[4])) for b in best], open('runs/best.pkl', 'wb'))
