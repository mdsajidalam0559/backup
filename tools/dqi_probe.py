"""Probe the DQI decoder state at a cut point: simulate a prefix of the circuit on shots with KNOWN errors.

Writes the prefix circuit once (header + first CUT body lines of the .kmx), simulates `--shots` shots drawn from
the verifier's DQI distribution (errors kept), and saves to OUT.npz: errors (positions/values), syndromes,
the final value of every qubit (as bits), and the 70 syndrome registers as field elements.

Usage: python tools/dqi_probe.py circuit.kmx CUT OUT.npz [--shots 256] [--weights 35,20,5,0]
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'data' / 'verifiers'))
import kickmix as km  # noqa: E402
from dqi import verify_submission_dqi as V  # noqa: E402

M, NS, DEG = 4095, 70, 12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kmx')
    ap.add_argument('cut', type=int, help='number of body lines (after the register header) to keep')
    ap.add_argument('out')
    ap.add_argument('--shots', type=int, default=256)
    ap.add_argument('--weights', default='', help='comma list of error weights to cycle through (default: DQI distribution)')
    ap.add_argument('--seed', type=int, default=7)
    a = ap.parse_args()

    prefix = Path(a.kmx).with_suffix(f'.prefix{a.cut}.kmx')
    if not prefix.exists():
        with open(a.kmx) as fi, open(prefix, 'w') as fo:
            body = 0
            for line in fi:
                if line.startswith(('APPEND_TO_REGISTER', 'REGISTER')):
                    fo.write(line)
                    continue
                if body >= a.cut:
                    continue  # keep scanning for late header lines (none expected)
                fo.write(line)
                body += 1
    circ = km.Circuit.from_file(str(prefix), format='kmx')
    full_regs = circ.register_data

    tables = V.FieldTables(km.GF2Field(DEG))
    rng = np.random.default_rng(a.seed)
    n = a.shots
    if a.weights:
        ws = [int(x) for x in a.weights.split(',')]
        weights = np.array(list(itertools.islice(itertools.cycle(ws), n)))
    else:
        probs = V.optimal_dqi_weights(M, NS // 2, DEG, V.default_num_accepted_values(DEG)) ** 2
        weights = rng.choice(len(probs), size=n, p=probs)
    mbuc = rng.integers(0, 1 << DEG, size=(n, M), dtype=np.int64)
    syn = np.zeros((n, NS), dtype=np.int64)
    pos_all = np.full((n, NS // 2), -1, dtype=np.int64)
    val_all = np.zeros((n, NS // 2), dtype=np.int64)
    rows = np.arange(1, NS + 1, dtype=np.int64)[:, None]
    for s in range(n):
        k = int(weights[s])
        if k == 0:
            continue
        pos = rng.choice(M, size=k, replace=False)
        vals = rng.integers(1, 1 << DEG, size=k, dtype=np.int64)
        exps = (tables.log[vals][None, :] + rows * pos[None, :]) % tables.order
        syn[s] = np.bitwise_xor.reduce(tables.antilog[exps], axis=1)
        pos_all[s, :k], val_all[s, :k] = pos, vals

    sim = km.Simulator(batch_size=n, debug_print=False, seed=a.seed)
    sim.use_same_registers_as(circ)
    s_regs = [full_regs[f'S{i}'] for i in range(NS)]
    e_regs = [full_regs[f'E{j}'] for j in range(M)]
    sim.write_across_shots(km.array([q for r in s_regs for q in r]), V.to_bits(syn, DEG))
    sim.write_across_shots(km.array([b for r in e_regs for b in r]), V.to_bits(mbuc, DEG))
    sim.do(circ)
    allq = km.array([km.q(i) for i in range(circ.num_qubits)])
    qbits = sim.read_across_shots(allq)  # (num_qubits, n)
    s_ids = np.array([[q.id for q in r] for r in s_regs])  # (70, 12)
    s_vals = (qbits[s_ids].astype(np.int64) << np.arange(DEG)[None, :, None]).sum(axis=1).T  # (n, 70)
    np.savez(a.out, weights=weights, positions=pos_all, values=val_all, syndromes=syn, qbits=qbits,
             s_ids=s_ids, s_vals=s_vals, mbuc=mbuc[:, :8])
    print(f'saved {a.out}: shots {n}, qubits {circ.num_qubits}, weights {np.bincount(weights)}')


if __name__ == '__main__':
    main()
