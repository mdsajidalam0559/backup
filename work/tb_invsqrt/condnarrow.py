#!/usr/bin/env python3
"""condnarrow.py -- for each Toffoli-like gate: is there a classical bit c (current value) such that the gate's flip
(product & active mask) is 0 wherever c == 0 (or wherever c == 1)?  Then conditioning the gate additionally on c
(or on NOT c) halves its expected cost (if c is a fair coin independent of the current condition)."""
import sys

import numpy as np

import sim

rng = np.random.default_rng(3)


def main():
    hdr, ops = sim.parse(sys.argv[1])
    mode = sys.argv[2] if len(sys.argv) > 2 else 'rand'
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    s = sim.Sim(39, mode, seed)
    found = []

    def hook(i, s):
        op = ops[i]
        if op[0] not in sim.TOF:
            return
        m = s.mask(op)
        S = s.S
        q = op[1]
        if op[0] == 'CCX':
            p = S[q[0]] & S[q[1]]
        elif op[0] == 'CSWAP':
            p = S[q[0]] & (S[q[1]] ^ S[q[2]])
        else:
            p = S[q[0]] & S[q[1]] & S[q[2]]
        f = p & m & sim.PADMASK
        act = sim.popcount(m)
        nf = sim.popcount(f)
        keys = list(s.bits.keys())
        if not keys:
            return
        if nf == 0:
            print(i, sim.op_text(op), 'NEVER FIRES', act / sim.NX, flush=True)
            return
        if nf < 64:
            print(i, sim.op_text(op), 'RARE nf=%d' % nf, flush=True)
            return
        idx = np.flatnonzero(sim.unpack(f))
        sm = idx if len(idx) <= 256 else rng.choice(idx, 256, replace=False)
        w = sm >> 6
        sh = (sm & 63).astype(np.uint64)
        vals = np.array([(s.bits[k][w] >> sh) & np.uint64(1) for k in keys])
        all1 = np.flatnonzero(vals.all(axis=1))
        all0 = np.flatnonzero((vals == 0).all(axis=1))
        for kk, pol in [(a, 1) for a in all1] + [(a, 0) for a in all0]:
            c = s.bits[keys[kk]]
            bad = f & (~c if pol == 1 else c)
            if bad.any():
                continue
            # usefulness: fraction of active lanes where gate would still run
            keep = sim.popcount(m & (c if pol == 1 else ~c))
            if keep < act:
                found.append((i, keys[kk], pol, act / sim.NX, keep / sim.NX))
                print(i, sim.op_text(op), 'nf=%d' % nf, 'cond b%d==%d: active %.4f -> %.4f' % (keys[kk], pol, act / sim.NX,
                                                                                 keep / sim.NX), flush=True)

    s.run(ops, hook=hook)
    print('done', len(found))


if __name__ == '__main__':
    main()
