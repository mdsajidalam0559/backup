"""Qubit liveness profile of a kickmix circuit (.kmb/.kmx).

Cuts the instruction stream into segments at points with an empty condition stack, simulates a
sample of inputs segment by segment, and snapshots every qubit at each cut. A qubit counts as
*free* over a gap between two of its touches when it is zero on every sampled shot at some cut
inside the gap (nothing touches it in the gap, so it stays zero). Otherwise it is *live*.
Short gaps with no cut inside are counted live (conservative).

Output: peak live count, the cut ranges at the peak, and a coarse profile with cumulative
Toffoli-like counts so the stages can be identified.

Usage: python tools/liveness.py circuit.kmb [--samples 8192] [--seg 40] [--task invsqrt]
"""
from __future__ import annotations

import argparse
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import kickmix as km

TOFF = {'CCX', 'CCZ', 'CSWAP'}
QRE = re.compile(r'\bq(\d+)\b')


def load_text(path: str) -> list[str]:
    c = km.Circuit.from_file(path, format='auto')
    with tempfile.NamedTemporaryFile('w+', suffix='.kmx', delete=False) as f:
        tmp = f.name
    c.to_file(tmp, format='kmx')
    return Path(tmp).read_text().splitlines()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('circuit')
    ap.add_argument('--samples', type=int, default=8192)
    ap.add_argument('--seg', type=int, default=40, help='target instructions per segment')
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()

    lines = load_text(a.circuit)
    header = [l for l in lines if l.startswith(('APPEND_TO_REGISTER', 'REGISTER'))]
    body = [l for l in lines if l and not l.startswith(('APPEND_TO_REGISTER', 'REGISTER', '#'))]
    full = km.Circuit.from_file(a.circuit, format='auto')
    nq = full.num_qubits
    x_ids = [q.id for q in full.register_data['x']]

    # Cut points at condition depth 0, about every `seg` instructions.
    cuts, depth, last = [0], 0, 0
    touches: list[list[int]] = [[] for _ in range(nq)]
    toff_cum = [0]
    t = 0
    for i, l in enumerate(body):
        op = l.split()[0]
        if op == 'PUSH_CONDITION':
            depth += 1
        elif op == 'POP_CONDITION':
            depth -= 1
        for m in QRE.finditer(l):
            touches[int(m.group(1))].append(i)
        if op in TOFF:
            t += 1
        if depth == 0 and i + 1 - last >= a.seg:
            cuts.append(i + 1)
            last = i + 1
            toff_cum.append(t)
    if cuts[-1] != len(body):
        cuts.append(len(body))
        toff_cum.append(t)

    # Inputs: random x plus the small-x edge.
    rng = np.random.default_rng(a.seed)
    max_x = 3 * (2**10 - 2) ** 2
    n = a.samples
    xs = np.concatenate([np.arange(1, 257), rng.integers(1, max_x + 1, n - 256)]).astype(np.uint64)
    xbits = ((xs[None, :] >> np.arange(22, dtype=np.uint64)[:, None]) & 1) == 1

    sim = km.Simulator(batch_size=n, debug_print=False, seed=a.seed)
    sim.use_same_registers_as(full)
    sim.write_across_shots(km.array([km.q(i) for i in x_ids]), xbits)
    allq = km.array([km.q(i) for i in range(nq)])
    nonzero = np.zeros((len(cuts), nq), dtype=bool)
    nonzero[0] = sim.read_across_shots(allq).any(axis=1)
    hdr = '\n'.join(header)
    with tempfile.TemporaryDirectory() as td:
        for k in range(1, len(cuts)):
            seg = body[cuts[k - 1]:cuts[k]]
            p = Path(td) / 's.kmx'
            p.write_text(hdr + '\n' + '\n'.join(seg) + '\n')
            sim.do(km.Circuit.from_file(str(p), format='kmx'))
            nonzero[k] = sim.read_across_shots(allq).any(axis=1)

    # live[k, q]: qubit q is live at cut k.
    live = np.ones((len(cuts), nq), dtype=bool)
    cut_arr = np.array(cuts)
    for q in range(nq):
        if q in x_ids:
            continue
        ts = touches[q]
        bounds = [-1] + ts + [len(body)]
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            ks = np.flatnonzero((cut_arr > lo) & (cut_arr <= hi))
            if len(ks) and not nonzero[ks, q].any():
                live[ks, q] = False
    count = live.sum(axis=1)
    peak = int(count.max())
    print(f'qubits {nq} (x: {len(x_ids)}), instructions {len(body)}, cuts {len(cuts)}, '
          f'Toffoli-like (static) {t}')
    print(f'peak live {peak}; cuts at peak: {int((count == peak).sum())} of {len(cuts)}; '
          f'at >= peak-1: {int((count >= peak - 1).sum())}')
    # Peak runs, with Toffoli positions.
    runs, start = [], None
    for k, c in enumerate(count):
        if c == peak and start is None:
            start = k
        if c != peak and start is not None:
            runs.append((start, k - 1)); start = None
    if start is not None:
        runs.append((start, len(count) - 1))
    for s, e in runs[:40]:
        print(f'  peak run: instr {cuts[s]}..{cuts[e]}  toffoli {toff_cum[s]}..{toff_cum[e]}')
    # Coarse profile.
    step = max(1, len(cuts) // 60)
    print('profile (instr, cum toffoli, live):')
    for k in range(0, len(cuts), step):
        print(f'  {cuts[k]:>6} {toff_cum[k]:>6} {count[k]:>3} ' + '#' * int(count[k]))


if __name__ == '__main__':
    main()
