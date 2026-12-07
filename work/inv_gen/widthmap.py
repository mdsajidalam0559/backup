#!/usr/bin/env python3
"""widthmap.py -- exact busy-wire profile of an invsqrt kmx over all x.

A wire is BUSY after op i if it is non-zero on some lane (x) in some measurement mode (zero, one, rand1).
Writes busy.npy: uint64 bitmask per op (after op i), union over modes.

usage: widthmap.py CIRCUIT.kmx [out.npy]
"""
import sys
import time

import numpy as np

import sim


def profile(ops, nq, mode, seed=1):
    s = sim.Sim(nq, mode, seed)
    busy = 0
    out = np.zeros(len(ops), np.uint64)
    for i, op in enumerate(ops):
        s.step(op)
        for q in op[1]:
            if (s.S[q] & sim.PADMASK).any():
                busy |= 1 << q
            else:
                busy &= ~(1 << q)
        out[i] = busy
    return out


def main():
    path = sys.argv[1]
    outp = sys.argv[2] if len(sys.argv) > 2 else 'busy.npy'
    h, ops = sim.parse(path)
    nq = sim.nqubits(h, ops)
    tot = np.zeros(len(ops), np.uint64)
    for mode, seed in (('zero', 0), ('one', 0), ('rand', 1)):
        t0 = time.time()
        b = profile(ops, nq, mode, seed)
        tot |= b
        print(mode, 'done %.1fs' % (time.time() - t0), flush=True)
    np.save(outp, tot)
    cnt = np.array([bin(int(v)).count('1') for v in tot])
    print('nq', nq, 'max busy', cnt.max(), 'ops at max', int((cnt == cnt.max()).sum()))
    for w in range(cnt.max() - 3, cnt.max() + 1):
        print('width', w, 'ops', int((cnt == w).sum()))


if __name__ == '__main__':
    main()
