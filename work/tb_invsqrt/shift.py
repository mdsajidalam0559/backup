#!/usr/bin/env python3
"""shift.py -- time-shifted affine test.  For each unconditioned level-0 CCX j (target t), over the window of ops that do
not reference t (left of j and right of j), test whether the product a*b (value at j) equals an affine combination
of the other wires' values at some time i in the window.  Then t ^= L can be applied with CX/X at time i and the CCX
deleted.  Sampled lanes for the search (random + x<128), candidates printed for exact verification."""
import pickle
import sys

import numpy as np

import sim
from analyze import solve

rng = np.random.default_rng(17)
NL = 2048


CONDMODE = len(sys.argv) > 2 and 'cond' in sys.argv[2]
CSW = len(sys.argv) > 2 and 'cswap' in sys.argv[2]


def main():
    hdr, ops = sim.parse(sys.argv[1])
    n = len(ops)
    lanes = np.unique(np.concatenate([np.arange(127), rng.choice(sim.NX, NL - 127, replace=False)]))
    w = lanes >> 6
    sh = (lanes & 63).astype(np.uint64)
    s = sim.Sim(39, 'rand', 1)
    hist = []          # state BEFORE op i, sampled: list of 39 python ints
    lvl = 0
    levels = []

    def toint(v):
        bits = ((v[w] >> sh) & np.uint64(1)).astype(np.uint8)
        return int.from_bytes(np.packbits(bits, bitorder='little').tobytes(), 'little')

    nonlin = []
    masks = {}
    for i, op in enumerate(ops):
        hist.append([toint(s.S[q]) for q in range(39)])
        if op[0] in ('CCX', 'CSWAP') and (op[3] is not None or lvl):
            masks[i] = toint(s.mask(op))
        levels.append(lvl)
        if op[0] == 'PUSH_CONDITION':
            lvl += 1
        elif op[0] == 'POP_CONDITION':
            lvl -= 1
        s.step(op)
        nm = op[0]
        lin = nm in ('CX', 'X', 'SWAP', 'Z', 'CZ', 'Z_POW', 'NEG', 'CCZ', 'BIT_INVERT', 'BIT_STORE0', 'BIT_STORE1',
                     'PUSH_CONDITION', 'POP_CONDITION') and op[3] is None and levels[i] == 0
        nonlin.append(not lin)
    hist.append([toint(s.S[q]) for q in range(39)])
    ones = (1 << len(lanes)) - 1
    print('history recorded', flush=True)
    cands = []
    for j, op in enumerate(ops):
        if op[0] != ('CSWAP' if CSW else 'CCX'):
            continue
        cond = op[3] is not None or levels[j] != 0
        if cond != CONDMODE:
            continue
        M = masks[j] if cond else ones
        if CSW:
            c, x, y = op[1]
            p = hist[j][c] & (hist[j][x] ^ hist[j][y]) & M
            t = x
        else:
            a, b, t = op[1]
            p = hist[j][a] & hist[j][b] & M
        times = set()

        def blocked(o):
            if t in o[1] or (CSW and op[1][2] in o[1]):
                return True
            if cond and (o[0] in ('PUSH_CONDITION', 'POP_CONDITION') or (op[3] is not None and o[2] == op[3])):
                return True
            return False
        # left window: states before op i for i in (k, j], where op k references t
        i = j - 1
        times.add(j)
        while i >= 0 and not blocked(ops[i]):
            if nonlin[i]:
                times.add(i + 1)   # state after the nonlinear op i
            i -= 1
        times.add(i + 1)
        # right window: states before op i for i in [j+1, k]
        i = j + 1
        while i < n and not blocked(ops[i]):
            if nonlin[i - 1] and i - 1 != j:
                times.add(i)
            i += 1
        times.add(min(i, n))
        times.discard(j)  # A-test at j already done
        for ti in sorted(times):
            if not cond and ti != j + 1 and levels[min(ti, n - 1)] != 0:
                continue
            if CSW:
                feats = [hist[ti][q] & M for q in range(39) if q not in (x, y)] + [(hist[ti][x] ^ hist[ti][y]) & M, M]
            else:
                feats = [hist[ti][q] & M for q in range(39) if q != t] + [M]
            sol = solve(feats, p)
            if sol is not None:
                wires = ([q for q in range(39) if q not in (x, y)] + ['xy', '1']) if CSW else ([q for q in range(39) if q != t] + ['1'])
                L = [wires[k] for k in sol]
                cands.append((j, ti, L))
                print('CAND', j, sim.op_text(op), 'at time', ti, 'L =', L, flush=True)
                break
    pickle.dump(cands, open('shift_cands.pkl', 'wb'))
    print('done', len(cands))


if __name__ == '__main__':
    main()
