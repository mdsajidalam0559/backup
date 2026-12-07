#!/usr/bin/env python3
"""qwin.py -- write-only windows on one target with >= 2 CCX: formal quadratic-form rank of the total flip.
Symbolic affine tracking of wires between the first gate and the last gate of the window (nonlinear writes to other
wires create fresh symbols).  Report windows where rank/2 < #CCX."""
import sys

import sim
from windows import reads_writes


def rank_alt(pairs, nsym):
    # alternating matrix B over GF(2), rows as ints
    B = [0] * nsym
    for l1, l2 in pairs:
        for i in range(nsym):
            if (l1 >> i) & 1:
                B[i] ^= l2
            if (l2 >> i) & 1:
                B[i] ^= l1
    # diagonal cancels automatically (l1_i l2_i + l2_i l1_i)
    r = 0
    rows = [b for b in B]
    piv = []
    for b in rows:
        for p, v in piv:
            if (b >> p) & 1:
                b ^= v
        if b:
            piv.append((b.bit_length() - 1, b))
            r += 1
    return r


def main():
    hdr, ops = sim.parse(sys.argv[1])
    n = len(ops)
    for i, op in enumerate(ops):
        if op[0] != 'CCX' or op[3] is not None:
            continue
        t = op[1][2]
        # walk forward, collecting CCX on target t (unconditioned, not inside block -> check level)
        # symbolic state: wire -> affine int (bit 0 = const)
        sym = {w: 1 << (w + 1) for w in range(39)}
        nsym = 40
        pairs = []
        gates = []
        j = i
        lvl = 0
        while j < n:
            o = ops[j]
            nm, q = o[0], o[1]
            if nm == 'PUSH_CONDITION':
                lvl += 1
            elif nm == 'POP_CONDITION':
                lvl -= 1
                if lvl < 0:
                    break
            r, w = reads_writes(o)
            if t in r and not (nm == 'CCX' and q[2] == t):
                break
            if nm == 'CCX' and q[2] == t:
                if o[3] is not None or lvl:
                    break
                pairs.append((sym[q[0]], sym[q[1]]))
                gates.append(j)
            elif o[3] is not None or lvl:
                # conditioned op: if it writes something, make fresh symbols
                for x in w:
                    if x != t:
                        sym[x] = 1 << nsym
                        nsym += 1
            elif nm == 'CX':
                sym[q[1]] ^= sym[q[0]]
            elif nm == 'X':
                sym[q[0]] ^= 1
            elif nm == 'SWAP':
                sym[q[0]], sym[q[1]] = sym[q[1]], sym[q[0]]
            elif nm in ('HMR', 'R'):
                sym[q[0]] = 0
            else:
                for x in w:
                    sym[x] = 1 << nsym
                    nsym += 1
            j += 1
        if len(gates) >= 2:
            # only report maximal windows starting at i (i is first in window: previous write-read boundary)
            r = rank_alt([(a >> 1, b >> 1) for a, b in pairs], nsym)
            # const terms: (a0 + l1)(b0 + l2) -> constants make linear terms; rank uses linear parts only
            print('window from %d: CCX gates %s rank %d -> needs %d ANDs (has %d)' % (i, gates, r, r // 2, len(gates)))


if __name__ == '__main__':
    main()
