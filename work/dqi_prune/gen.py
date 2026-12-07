"""Write psim/kmbsim input batches with per-shot metadata (k, positions, values).

Usage: python gen.py OUT.bin --ks 20,21,22 --batches N --W 32 --seed S      (each batch: k drawn uniformly from ks)
       python gen.py OUT.bin --dist --batches N ...                           (verifier weight distribution)
Optional --forcepos FILE.npy: not used. Metadata -> OUT.meta.npz (k[shots], pos[shots,35], val[shots,35]).
"""
import argparse, sys
import numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/data/verifiers')
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/tb_dqi')
import kickmix as km
from dqi import verify_submission_dqi as V
import kmb as K
M, NS, DEG = 4095, 70, 12
ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('--ks', default=None); ap.add_argument('--dist', action='store_true')
ap.add_argument('--batches', type=int, default=4); ap.add_argument('--W', type=int, default=32); ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--kmb', default='/home/sajid/Work/google_quantum_ai/work/v6/stage/dqi.kmb')
a = ap.parse_args()
k = K.read(a.kmb)
regs = {name: ids for name, ids, isq in k.registers}
qids = np.concatenate([regs[f'S{i}'] for i in range(NS)]).astype(np.int32)
bids = np.concatenate([regs[f'E{j}'] for j in range(M)]).astype(np.int32)
tables = V.FieldTables(km.GF2Field(DEG))
wp = V.optimal_dqi_weights(4095, 35, 12, 2016) ** 2
rng = np.random.default_rng(a.seed)
shots = a.W * 64
rows = np.arange(1, NS + 1, dtype=np.int64)[:, None]
ks = [int(x) for x in a.ks.split(',')] if a.ks else None
allk, allpos, allval = [], [], []
with open(a.out, 'wb') as f:
    np.array([a.batches, a.W, len(qids), len(bids)], dtype=np.int32).tofile(f)
    qids.tofile(f); bids.tofile(f)
    for bi in range(a.batches if a.batches > 0 else 0):
        if a.dist: kk = rng.choice(len(wp), size=shots, p=wp)
        else: kk = rng.choice(ks, size=shots)
        mbuc = rng.integers(0, 4096, size=(shots, M), dtype=np.int64)
        syn = np.zeros((shots, NS), dtype=np.int64); ph = np.zeros(shots, bool)
        pos_a = -np.ones((shots, 35), np.int16); val_a = np.zeros((shots, 35), np.int16)
        for s in range(shots):
            kx = int(kk[s])
            if kx == 0: continue
            pos = rng.choice(M, size=kx, replace=False)
            vals = rng.integers(1, 4096, size=kx, dtype=np.int64)
            exps = (tables.log[vals][None, :] + rows * pos[None, :]) % tables.order
            syn[s] = np.bitwise_xor.reduce(tables.antilog[exps], axis=1)
            ph[s] = sum(int(x).bit_count() for x in vals & mbuc[s, pos]) & 1 == 1
            pos_a[s, :kx] = pos; val_a[s, :kx] = vals
        out = []
        for vals_, nreg in ((syn, NS), (mbuc, M)):
            packed = np.empty((nreg, DEG, shots // 8), dtype=np.uint8)
            for b in range(DEG):
                packed[:, b, :] = np.packbits(((vals_ >> b) & 1).astype(np.uint8).T, axis=1, bitorder='little')
            out.append(packed.tobytes())
        out.append(np.packbits(ph.astype(np.uint8), bitorder='little').tobytes())
        f.write(b''.join(out))
        allk.append(kk); allpos.append(pos_a); allval.append(val_a)
if a.batches > 0: np.savez_compressed(a.out + '.meta.npz', k=np.concatenate(allk), pos=np.concatenate(allpos), val=np.concatenate(allval))
print('wrote', a.out, a.batches, 'x', shots)
