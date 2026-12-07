#!/usr/bin/env python3
"""lend.py CIRCUIT -- lendable wires: at every level-0 epoch (state before op i), which wires are affine-dependent on the
other wires (value in the affine span of the others, incl. zero wires).  Sampled lanes (all x < 20000 + random).
Saves dep[i] (bitmask over 39 wires, -1 if not a level-0 epoch: inherit) and relations to lend_tb.pkl."""
import pickle
import sys

import numpy as np

import sim

rng = np.random.default_rng(11)


def main():
    hdr, ops = sim.parse(sys.argv[1])
    lanes = np.concatenate([np.arange(20000), rng.choice(np.arange(20000, sim.NX), 6000, replace=False)])
    w = lanes >> 6
    sh = (lanes & 63).astype(np.uint64)
    ones = (1 << len(lanes)) - 1

    def toint(v):
        return int.from_bytes(np.packbits(((v[w] >> sh) & np.uint64(1)).astype(np.uint8), bitorder='little').tobytes(),
                              'little')

    s = sim.Sim(39, 'rand', 1)
    lvl = 0
    prev = True
    dep = {}
    cur = 0
    for i, op in enumerate(ops):
        if lvl == 0 and prev:
            vecs = [toint(s.S[q]) for q in range(39)] + [ones]
            basis = []
            m = 0
            for k, v in enumerate(vecs):
                c = 1 << k
                for p, bv, bc in basis:
                    if (v >> p) & 1:
                        v ^= bv
                        c ^= bc
                if v:
                    basis.append((v.bit_length() - 1, v, c))
                else:
                    m |= c
            # m = union of supports of the null combos found (each null combo is reduced against earlier basis
            # vectors, so union over the null basis = set of dependent wires)
            cur = m & ((1 << 39) - 1)
        dep[i] = cur if lvl == 0 else 0
        nm = op[0]
        if nm == 'PUSH_CONDITION':
            lvl += 1
        elif nm == 'POP_CONDITION':
            lvl -= 1
        s.step(op)
        prev = not (nm in ('CX', 'X', 'SWAP', 'Z', 'CZ', 'Z_POW', 'NEG', 'CCZ', 'BIT_INVERT') and op[3] is None
                    and lvl == 0)
    pickle.dump(dep, open('lend_tb.pkl', 'wb'))
    import collections
    cnt = collections.Counter(bin(v).count('1') for v in dep.values())
    print('dependent-wire count histogram', sorted(cnt.items()))


if __name__ == '__main__':
    main()
