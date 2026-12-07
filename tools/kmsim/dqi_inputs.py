"""Write kmsim input batches for the DQI circuit, sampled from the verifier's distribution.

Usage: python tools/kmsim/dqi_inputs.py CIRCUIT.kmx OUT.bin --batches 4 --W 64 --seed 1 [--weights 35,30]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'data' / 'verifiers'))
import kickmix as km  # noqa: E402
from dqi import verify_submission_dqi as V  # noqa: E402

M, NS, DEG = 4095, 70, 12


def register_ids(kmx: str):
    regs, members = {}, {}
    with open(kmx) as f:
        for line in f:
            if line.startswith('APPEND_TO_REGISTER'):
                _, el, r = line.split()
                members.setdefault(r, []).append(el)
            elif line.startswith('REGISTER'):
                _, r, name = line.split(maxsplit=2)
                regs[name.strip().strip('"')] = r
            elif members and not line.startswith(('APPEND', 'REGISTER')):
                break
    return {name: [int(e[1:]) for e in members[r]] for name, r in regs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kmx'); ap.add_argument('out')
    ap.add_argument('--batches', type=int, default=4)
    ap.add_argument('--W', type=int, default=64)
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    ids = register_ids(a.kmx)
    qids = np.array([q for i in range(NS) for q in ids[f'S{i}']], dtype=np.int32)
    bids = np.array([b for j in range(M) for b in ids[f'E{j}']], dtype=np.int32)
    spec = V.ProblemSpecDQI.benchmark_instance()
    tables = V.FieldTables(km.GF2Field(DEG))
    rng = np.random.default_rng(a.seed)
    shots = a.W * 64
    with open(a.out, 'wb') as f:
        np.array([a.batches, a.W, len(qids), len(bids)], dtype=np.int32).tofile(f)
        qids.tofile(f); bids.tofile(f)
        for _ in range(a.batches):
            syn, mbuc, _ = V.sample_shots(spec, tables, rng, shots)
            for vals, nreg in ((syn, NS), (mbuc, M)):
                # (nreg*DEG, W) uint64, register-major little-endian, shot s at bit s of the shot axis.
                packed = np.empty((nreg, DEG, shots // 8), dtype=np.uint8)
                for k in range(DEG):
                    packed[:, k, :] = np.packbits(((vals >> k) & 1).astype(np.uint8).T, axis=1, bitorder='little')
                packed.reshape(nreg * DEG, shots // 8).view(np.uint64).tofile(f)
                del packed
    print(f'wrote {a.out}: {a.batches} batches x {shots} shots, {len(qids)} input qubits, {len(bids)} input bits')


if __name__ == '__main__':
    main()
