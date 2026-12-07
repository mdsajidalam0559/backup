"""Extract, for every x, the firing bits of each non-Clifford rotation and the final phase of an invsqrt circuit.

The circuit is split into segments ending just before each rotation Z_POW. After each segment the rotation qubit is
read across shots (vectorized), so one simulation pass gives b_j(x) in {0,1} for every rotation j. The final phase is
read per shot, as the official verifier does. Output: npz with B (n_x, n_rot) uint8, phase (n_x,) uint64 (units of
2^-64 turns), angles (n_rot,) Fraction strings, rotation line indices.

usage: extract.py CIRCUIT.kmx OUT.npz [--seed S] [--max-x N]
"""
import argparse
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/data/verifiers')
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/data/kickmix')
import kickmix as km  # noqa: E402
from invsqrt import verify_submission_invsqrt as V  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kmx'); ap.add_argument('out')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--max-x', type=int, default=0)
    ap.add_argument('--batch', type=int, default=16384)
    ap.add_argument('--x-start', type=int, default=0)
    a = ap.parse_args()
    lines = Path(a.kmx).read_text().splitlines()
    head = [i for i, l in enumerate(lines) if l.startswith('APPEND_TO_REGISTER')]
    header = lines[:max(head) + 1]
    body = lines[max(head) + 1:]
    rot = []
    for i, l in enumerate(body):
        if l.startswith('Z_POW '):
            parts = l.split(); q, t = parts[1], parts[2]
            if V.z_pow_class(Fraction(t)) == 'rotation':
                assert len(parts) == 3, ('conditioned rotation not supported', l)
                rot.append((i, q, t))
    print('rotations', len(rot), flush=True)
    cuts = [r[0] for r in rot] + [len(body)]
    segs, prev = [], 0
    tmp = Path(a.out).with_suffix('.segs'); tmp.mkdir(exist_ok=True)
    for k, c in enumerate(cuts):
        p = tmp / f'seg{k}.kmx'
        p.write_text('\n'.join(header + body[prev:c]) + '\n')
        segs.append(km.Circuit.from_file(str(p), format='kmx'))
        prev = c + 1
    full = km.Circuit.from_file(a.kmx, format='kmx')
    spec = V.ProblemSpecInvSqrt.for_n_p(V.N_P)
    max_x = a.max_x or spec.max_x
    x0 = a.x_start
    x_reg, scratch = V.validate_registers(full, spec)
    rots = [_rot(tmp, header, body, rot[k], k) for k in range(len(rot))]
    qid = {f'q{i}': i for i in range(full.num_qubits)}
    nr = len(rot)
    Bm = np.zeros((max_x - x0, nr), dtype=np.uint8)
    ph = np.zeros(max_x - x0, dtype=np.uint64)
    sim = km.Simulator(batch_size=a.batch, debug_print=False, counting_operations=False, seed=a.seed)
    width = len(x_reg)
    for start in range(x0, max_x, a.batch):
        xs = (np.arange(start, start + a.batch, dtype=np.uint64) % np.uint64(spec.max_x)) + np.uint64(1)
        n = min(a.batch, max_x - start)
        o = start - x0
        sim.clear_for_shot()
        sim.write_across_shots(x_reg, V.to_bits(xs, width))
        for k in range(nr):
            sim.do(segs[k])
            b = sim.read_across_shots(km.array([km.q(qid[rot[k][1]])]))
            Bm[o:o + n, k] = np.asarray(b).reshape(-1)[:n]
            # apply the rotation itself so the state/phase continue exactly as in the circuit
            sim.do(rots[k])
        sim.do(segs[nr])
        if not np.array_equal(V.from_bits(sim.read_across_shots(x_reg)), xs):
            raise SystemExit('x not restored')
        ph[o:o + n] = [V.half_turns_to_units(sim.read_shot_phase(i)) for i in range(n)]
        if (start // a.batch) % 20 == 0:
            print('done', start + n, '/', max_x, flush=True)
    np.savez(a.out, B=Bm, phase=ph, angles=np.array([r[2] for r in rot]), lines=np.array([r[0] for r in rot]),
             qubits=np.array([r[1] for r in rot]))
    print('saved', a.out)


def _rot(tmp, header, body, r, k):
    p = tmp / f'rot{k}.kmx'
    p.write_text('\n'.join(header + [body[r[0]]]) + '\n')
    return km.Circuit.from_file(str(p), format='kmx')


if __name__ == '__main__':
    main()
