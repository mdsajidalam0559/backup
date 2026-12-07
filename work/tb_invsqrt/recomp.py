#!/usr/bin/env python3
"""recomp.py -- find Toffoli products that equal (up to complement) a value some wire held EARLIER (then destroyed):
erase-then-recompute candidates.  Also live-wire count per op boundary."""
import hashlib
import pickle
import sys
from collections import defaultdict

import numpy as np

import sim


def fp(v):
    v = v & sim.PADMASK
    if int(v[0]) & 1:
        v = ~v & sim.PADMASK
    return hashlib.blake2b(v.tobytes(), digest_size=12).digest()


def main():
    hdr, ops = sim.parse(sys.argv[1])
    s = sim.Sim(39, 'rand', 1)
    held = {}  # wire -> (fp, start op)
    intervals = defaultdict(list)  # fp -> list of (wire, start, end)
    live = []
    prods = []

    def close(w, i):
        if w in held:
            f, st = held.pop(w)
            intervals[f].append((w, st, i))

    def hook(i, s):
        op = ops[i]
        if op[0] in sim.TOF:
            m = s.mask(op)
            q = op[1]
            S = s.S
            if op[0] == 'CCX':
                p = S[q[0]] & S[q[1]]
            elif op[0] == 'CSWAP':
                p = S[q[0]] & (S[q[1]] ^ S[q[2]])
            else:
                p = S[q[0]] & S[q[1]] & S[q[2]]
            full = not (m ^ sim.PADMASK).any()
            prods.append((i, fp(p), full))
        if i % 1 == 0:
            live.append(sum(1 for w in range(39) if (s.S[w] & sim.PADMASK).any()))

    for i, op in enumerate(ops):
        hook(i, s)
        s.step(op)
        r = set()
        n = op[0]
        q = op[1]
        if n in ('CX',):
            r = {q[1]}
        elif n in ('X', 'HMR', 'R'):
            r = {q[0]}
        elif n == 'CCX':
            r = {q[2]}
        elif n in ('CSWAP', 'SWAP'):
            r = set(q[-2:])
        for w in r:
            close(w, i)
            if (s.S[w] & sim.PADMASK).any():
                held[w] = (fp(s.S[w]), i)
    for w in list(held):
        close(w, len(ops))
    live.append(0)
    pickle.dump(live, open('live.pkl', 'wb'))
    print('peak live', max(live))
    nfound = 0
    for j, f, full in prods:
        cands = [iv for iv in intervals.get(f, []) if iv[2] <= j]
        cands_alive = [iv for iv in intervals.get(f, []) if iv[1] < j <= iv[2]]
        if cands or cands_alive:
            nfound += 1
            print(j, sim.op_text(ops[j]), 'full' if full else 'cond', 'earlier:', cands[-3:], 'alive:', cands_alive[:3])
    print('found', nfound)


if __name__ == '__main__':
    main()
