#!/usr/bin/env python3
"""deltaan.py CIRCUIT G [window] -- delete op G; Delta = phase change (state must be unchanged).  Find bits b with
Delta subset of {b=1}; then test Delta (on b-lanes) for quadratic span of wires at level-0 epochs after b is written."""
import sys

import numpy as np

import sim
from anytime import reduce_basis, in_span

rng = np.random.default_rng(41)


def run(ops, seed, skip=None):
    s = sim.Sim(39, 'rand', seed)
    snaps = {}
    lvl = 0
    prev = True
    for i, op in enumerate(ops):
        if lvl == 0 and prev:
            snaps[i] = None
        nm = op[0]
        if i != skip:
            s.step(op)
        if nm == 'PUSH_CONDITION':
            lvl += 1
        elif nm == 'POP_CONDITION':
            lvl -= 1
        prev = not (nm in ('CX', 'X', 'SWAP', 'Z', 'CZ', 'Z_POW', 'NEG', 'CCZ', 'BIT_INVERT') and op[3] is None
                    and lvl == 0)
    return s, list(snaps)


def main():
    hdr, ops = sim.parse(sys.argv[1])
    G = int(sys.argv[2])
    win = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
    sb, epochs = run(ops, 1)
    sd, _ = run(ops, 1, skip=G)
    assert not ((sb.S ^ sd.S) & sim.PADMASK).any()
    D = (sb.P ^ sd.P) & sim.PADMASK
    print('Delta lanes', sim.popcount(D))
    bw = {}
    for i, op in enumerate(ops):
        if op[0] in ('HMR', 'BIT_INVERT', 'BIT_STORE0', 'BIT_STORE1'):
            bw.setdefault(op[2], []).append(i)
    cand = []
    for b, v in sb.bits.items():
        if not (D & ~v).any():
            frac = sim.popcount(v & sim.PADMASK) / sim.NX
            cand.append((b, max(bw.get(b, [0])), frac))
    cand.sort(key=lambda c: c[1])
    print('bits containing Delta:', cand[:20])
    # quadratic test on b-lanes for the earliest-written candidate bits
    lanes_all = None
    for b, wt, frac in cand[:3]:
        bv = sb.bits[b]
        s = sim.Sim(39, 'rand', 1)
        # sample lanes where b=1
        idx = np.flatnonzero(sim.unpack(bv))
        sm = np.sort(rng.choice(idx, min(len(idx), 2400), replace=False))
        w = sm >> 6
        sh = (sm & 63).astype(np.uint64)

        def toint(v):
            bits = ((v[w] >> sh) & np.uint64(1)).astype(np.uint8)
            return int.from_bytes(np.packbits(bits, bitorder='little').tobytes(), 'little')
        tgt = toint(D)
        ones = (1 << len(sm)) - 1
        iu, ju = np.triu_indices(39, 1)
        hits = []
        eset = set(e for e in epochs if wt < e <= wt + win)
        for i, op in enumerate(ops):
            if i in eset:
                W = [toint(s.S[q]) for q in range(39)]
                B = reduce_basis([ones] + W + [W[a] & W[c] for a, c in zip(iu.tolist(), ju.tolist())])
                if in_span(B, tgt) is not None:
                    hits.append(i)
                    print('  HIT bit b%d at time %d' % (b, i), flush=True)
                    if len(hits) > 3:
                        break
            if i > wt + win:
                break
            s.step(op)
        print('bit', b, 'written at', wt, 'hits', hits)


if __name__ == '__main__':
    main()
