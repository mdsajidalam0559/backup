"""GF(2)-span test: is a model quantity bit a linear (affine) function of the 900 wires at a checkpoint?"""
import numpy as np, pickle, sys
from fail_ana import shot
S = 2048; TS = [22000000, 25000000, 27000000, 28000000, 29000000, 30000000, 31000000, 32400000]
d = np.fromfile('runs/map.probe', dtype=np.uint64).reshape(8, 900, 32)
wires = np.unpackbits(d.view(np.uint8).reshape(8, 900, 256), axis=2, bitorder='little').astype(np.uint8)
QS = pickle.load(open('runs/map_q.pkl', 'rb'))
good = np.array([q is not None for k, q in QS])
def rref_solver(Wt):
    # Wt: (n_samples, n_vars) -> returns function testing membership of vector v in column space
    A = np.concatenate([Wt, np.ones((Wt.shape[0], 1), np.uint8)], 1).T.copy()  # rows = vars (incl const), cols = samples
    # row-reduce A (vars x samples) to get basis of row space
    rows = []; piv = []
    A = A.astype(bool)
    basis = []
    for r in A:
        r = r.copy()
        for p, b in zip(piv, basis):
            if r[p]: r ^= b
        nz = np.flatnonzero(r)
        if len(nz): piv.append(nz[0]); basis.append(r)
    def inspan(v):
        r = v.astype(bool).copy()
        for p, b in zip(piv, basis):
            if r[p]: r ^= b
        return not r.any()
    return inspan, len(basis)
def qvec(key, bit):
    return np.array([((q[key] >> bit) & 1) if (q is not None and key in q) else 0 for k, q in QS], np.uint8)
want = [('jet', 0), ('jet', 1), ('jet', 30), ('A', 0), ('A', 10), ('B', 5), ('B', 20), ('tail', 2), ('lead', 0), ('lead', 8), ('q0', 3)]
syn = np.array([[0] * 70 if q is None else [0] * 70 for k, q in QS])
for ti, T in enumerate([]):
    inspan, rk = rref_solver(wires[ti][:, good].T)
    res = []
    for key in want:
        bits = sum(inspan(qvec(key, b)[good]) for b in range(12))
        res.append(f'{key}:{bits}')
    print(T, 'rank', rk, ' '.join(res), flush=True)
print('--- syndromes')
import cmodel
SY = []
for s in range(S):
    k, pos, val = shot('runs/map.meta', 0, s); SY.append(cmodel.case_from(pos, val)['syndrome'])
SY = np.array(SY)
for ti, T in enumerate(TS[:3]):
    inspan, rk = rref_solver(wires[ti].T)
    cnt = sum(inspan(((SY[:, i] >> b) & 1).astype(np.uint8)) for i in range(0, 70, 7) for b in range(12))
    print(T, 'syndrome bits in span (of 120 tested):', cnt, flush=True)
