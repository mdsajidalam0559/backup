#!/usr/bin/env python3
"""quadsolve.py CIRCUIT J T  -- for the phase product of gadget at J (CCZ or CCX->CZ->HMR), find the quadratic form
of the wires at time T (state before op T) equal to it, and verify on all lanes (rand seed 1, zero, one)."""
import sys

import numpy as np

import sim
from anytime import reduce_basis

rng = np.random.default_rng(5)


def prod_at(ops, j, S):
    op = ops[j]
    q = op[1]
    if op[0] == 'CCZ':
        return S[q[0]] & S[q[1]] & S[q[2]]
    u = [x for x in ops[j + 1][1] if x != q[2]][0]
    return S[q[0]] & S[q[1]] & S[u]


def main():
    hdr, ops = sim.parse(sys.argv[1])
    J, T = int(sys.argv[2]), int(sys.argv[3])
    lanes = np.unique(np.concatenate([np.arange(1024), rng.choice(sim.NX, 3000, replace=False)]))
    w = lanes >> 6
    sh = (lanes & 63).astype(np.uint64)
    ones = (1 << len(lanes)) - 1

    def toint(v):
        bits = ((v[w] >> sh) & np.uint64(1)).astype(np.uint8)
        return int.from_bytes(np.packbits(bits, bitorder='little').tobytes(), 'little')

    sol = None
    for mode, seed in (('rand', 1), ('zero', 0), ('one', 0), ('rand', 7)):
        s = sim.Sim(39, mode, seed)
        snap = {}
        for i, op in enumerate(ops):
            if i in (J, T):
                snap[i] = s.S.copy()
            s.step(op)
        g = prod_at(ops, J, snap[J]) & sim.PADMASK
        ST = snap[T]
        iu, ju = np.triu_indices(39, 1)
        terms = [('1',)] + [(a,) for a in range(39)] + [(a, b) for a, b in zip(iu.tolist(), ju.tolist())]
        if sol is None:
            vecs = []
            for t in terms:
                if t == ('1',):
                    vecs.append(ones)
                elif len(t) == 1:
                    vecs.append(toint(ST[t[0]]))
                else:
                    vecs.append(toint(ST[t[0]] & ST[t[1]]))
            B = reduce_basis(vecs)
            tgt = toint(g)
            c = 0
            for p, v, cc in B:
                if (tgt >> p) & 1:
                    tgt ^= v
                    c ^= cc
            if tgt:
                print('not in span on samples')
                return
            sol = [terms[k] for k in range(len(terms)) if (c >> k) & 1]
            print('solution terms:', sol)
        acc = np.zeros(sim.W, np.uint64)
        for t in sol:
            if t == ('1',):
                acc ^= sim.PADMASK
            elif len(t) == 1:
                acc ^= ST[t[0]]
            else:
                acc ^= ST[t[0]] & ST[t[1]]
        bad = sim.popcount((acc ^ g) & sim.PADMASK)
        print(mode, seed, 'mismatch lanes', bad, 'g pop', sim.popcount(g))


if __name__ == '__main__':
    main()
