#!/usr/bin/env python3
"""anytime.py -- phase-type targets tested at ANY level-0 time in the circuit (phases commute with time):
  R: the value under each Z_POW (rotation) -- affine span of the wires at time i?  (rotate there with CX/X wraps)
  C: each CCZ product / CCX->CZ->HMR phase -- equal to a single product of two wires (any polarity) at time i?
Sampled lanes; candidates are verified exactly later."""
import sys

import numpy as np

import sim

rng = np.random.default_rng(23)
NL = 2048


def reduce_basis(feats):
    basis = []
    for i, f in enumerate(feats):
        c = 1 << i
        for p, v, cc in basis:
            if (f >> p) & 1:
                f ^= v
                c ^= cc
        if f:
            basis.append((f.bit_length() - 1, f, c))
    return basis


def in_span(basis, t):
    c = 0
    for p, v, cc in basis:
        if (t >> p) & 1:
            t ^= v
            c ^= cc
    return None if t else c


def main():
    hdr, ops = sim.parse(sys.argv[1])
    lanes = np.unique(np.concatenate([np.arange(127), rng.choice(sim.NX, NL - 127, replace=False)]))
    w = lanes >> 6
    sh = (lanes & 63).astype(np.uint64)
    ones = (1 << len(lanes)) - 1

    def toint(v):
        bits = ((v[w] >> sh) & np.uint64(1)).astype(np.uint8)
        return int.from_bytes(np.packbits(bits, bitorder='little').tobytes(), 'little')

    s = sim.Sim(39, 'rand', 1)
    lvl = 0
    epochs = []   # (time index: state BEFORE op i, wires sampled)
    rtargets = []  # (z, wire, value)
    ctargets = []  # (j, kind, value)
    prev_nonlin = True
    for i, op in enumerate(ops):
        if lvl == 0 and prev_nonlin:
            epochs.append((i, [toint(s.S[q]) for q in range(39)]))
        nm = op[0]
        if nm == 'Z_POW':
            rtargets.append((i, op[1][0], toint(s.S[op[1][0]] & s.mask(op)), lvl, op[3]))
        if nm == 'CCZ':
            q = op[1]
            ctargets.append((i, 'CCZ', toint(s.S[q[0]] & s.S[q[1]] & s.S[q[2]] & s.mask(op))))
        if nm == 'CCX' and i + 2 < len(ops) and ops[i + 1][0] == 'CZ' and ops[i + 2][0] == 'HMR' \
                and ops[i + 2][1][0] == op[1][2] and op[1][2] in ops[i + 1][1] and ops[i + 1][3] is None:
            q = op[1]
            u = [x for x in ops[i + 1][1] if x != q[2]][0]
            ctargets.append((i, 'CCX-CZ-HMR', toint(s.S[q[0]] & s.S[q[1]] & s.S[u] & s.mask(op))))
        if nm == 'PUSH_CONDITION':
            lvl += 1
        elif nm == 'POP_CONDITION':
            lvl -= 1
        s.step(op)
        prev_nonlin = not (nm in ('CX', 'X', 'SWAP', 'Z', 'CZ', 'Z_POW', 'NEG', 'CCZ', 'BIT_INVERT') and op[3] is None
                           and lvl == 0)
    print('epochs', len(epochs), 'rotation targets', len(rtargets), 'phase targets', len(ctargets), flush=True)
    rhits = {}
    chits = {}
    for (ti, W) in epochs:
        basis = reduce_basis(W + [ones])
        for (z, wq, v, lv, cd) in rtargets:
            if z in rhits and len(rhits[z]) > 3:
                continue
            c = in_span(basis, v)
            if c is not None:
                L = [('1' if k == 39 else k) for k in range(40) if (c >> k) & 1]
                rhits.setdefault(z, []).append((ti, L))
        # pairwise products, all polarities, for phase targets
        if ctargets:
            tv = {}
            for (j, kind, v) in ctargets:
                tv.setdefault(v, []).append(j)
            for a in range(39):
                for b in range(a + 1, 39):
                    for pa in (0, 1):
                        for pb in (0, 1):
                            pr = (W[a] ^ (ones if pa else 0)) & (W[b] ^ (ones if pb else 0))
                            if pr in tv:
                                for j in tv[pr]:
                                    chits.setdefault(j, []).append((ti, a, pa, b, pb))
    for (z, wq, v, lv, cd) in rtargets:
        hs = [h for h in rhits.get(z, []) if h[0] != z]
        print('ROT', z, sim.op_text(ops[z]), 'lvl', lv, 'hits (time, L):', hs[:4])
    for (j, kind, v) in ctargets:
        print('PHASE', j, kind, sim.op_text(ops[j]), 'hits:', chits.get(j, [])[:4])


if __name__ == '__main__':
    main()
