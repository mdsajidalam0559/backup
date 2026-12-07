"""Write kmbsim input batches for DQI, with expected phases.

Mode 'verifier': reproduce the official verifier's exact shot draws for CIRCUIT.kmb (+salt).
Mode 'random':   draws from the verifier distribution with numpy seed.

Usage: kmpy gen_inputs.py CIRCUIT.kmb OUT.bin verifier [--salt S]          (102,400 shots, W=64 -> 25 batches)
       kmpy gen_inputs.py CIRCUIT.kmb OUT.bin random --seed 7 --batches 25
"""
import argparse, hashlib, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'data' / 'verifiers'))
sys.path.insert(0, str(HERE.parent))
import kickmix as km
from dqi import verify_submission_dqi as V
import kmb as K

M, NS, DEG = 4095, 70, 12

def file_sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 23), b''):
            h.update(b)
    return h.hexdigest()

_DRAW = None
def _call(bi):
    return _DRAW(bi)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kmb'); ap.add_argument('out'); ap.add_argument('mode')
    ap.add_argument('--salt', default='')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--batches', type=int, default=25)
    ap.add_argument('--W', type=int, default=64)
    ap.add_argument('--sha', default=None)
    ap.add_argument('--procs', type=int, default=4)
    a = ap.parse_args()
    k = K.read(a.kmb)
    regs = {name: ids for name, ids, isq in k.registers}
    qids = np.concatenate([regs[f'S{i}'] for i in range(NS)]).astype(np.int32)
    bids = np.concatenate([regs[f'E{j}'] for j in range(M)]).astype(np.int32)
    spec = V.ProblemSpecDQI.benchmark_instance()
    tables = V.FieldTables(km.GF2Field(DEG))
    wp = V.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    W = a.W; shots = W * 64
    if a.mode == 'verifier':
        sha = a.sha or file_sha(a.kmb)
        base_seed = V._initial_seed(sha, a.salt)
        nvb = spec.num_shots // 256
        seeds = np.random.SeedSequence(base_seed, pool_size=8).generate_state(8 * nvb, dtype=np.uint64).reshape(-1, 2, 4)
        assert shots % 256 == 0 and spec.num_shots % shots == 0
        nb = spec.num_shots // shots
        def draw(bi):
            outs = []
            for j in range(shots // 256):
                i = bi * (shots // 256) + j
                rng = np.random.default_rng(int.from_bytes(seeds[i, 0], 'little'))
                outs.append(V.sample_shots(spec, tables, rng, 256, wp))
            return [np.concatenate([o[t] for o in outs]) for t in range(3)]
        print('sha', sha, 'salt', repr(a.salt))
    elif a.mode == 'uniform':
        nb = a.batches
        rng = np.random.default_rng(a.seed)
        def draw(bi):
            return (rng.integers(0, 4096, size=(shots, NS)), rng.integers(0, 4096, size=(shots, M)), np.zeros(shots, bool))
    else:
        nb = a.batches
        rng = np.random.default_rng(a.seed)
        def draw(bi):
            return V.sample_shots(spec, tables, rng, shots, wp)
    global _DRAW
    def pack(bi):
        syn, mbuc, ph = draw(bi)
        out = []
        for vals, nreg in ((syn, NS), (mbuc, M)):
            packed = np.empty((nreg, DEG, shots // 8), dtype=np.uint8)
            for kk in range(DEG):
                packed[:, kk, :] = np.packbits(((vals >> kk) & 1).astype(np.uint8).T, axis=1, bitorder='little')
            out.append(packed.tobytes())
        out.append(np.packbits(ph.astype(np.uint8), bitorder='little').tobytes())
        return b''.join(out)
    _DRAW = pack
    import multiprocessing as mp
    with open(a.out, 'wb') as f:
        np.array([nb, W, len(qids), len(bids)], dtype=np.int32).tofile(f)
        qids.tofile(f); bids.tofile(f)
        if a.mode == 'verifier' and a.procs > 1:
            with mp.get_context('fork').Pool(a.procs) as pool:
                for bi, blob in enumerate(pool.imap(_call, range(nb))):
                    f.write(blob)
        else:
            for bi in range(nb):
                f.write(pack(bi))
    print(f'wrote {a.out}: {nb} x {shots}')

if __name__ == '__main__':
    main()
