#!/usr/bin/env python3
"""lendaff.py CIRCUIT LENDPKL -- for every CCX j (any level): is there a lendable wire u (untouched on a run containing j,
affine-dependent at some a in the run before c and at some b > j in the run) and an earlier level-0 time c in
[a, j] such that the product at j (on its active lanes) is an affine combination of the wires (other than u) at c?
Then: clear u at a, write the combination into u at c, replace the CCX by CX u t, HMR-erase u after j (CZ fix with
the CCX controls), restore u at b.  Sampled lanes; candidates are printed for exact construction."""
import pickle
import sys

import numpy as np

import sim
from anytime import reduce_basis, in_span

rng = np.random.default_rng(13)


RELAX = len(sys.argv) > 3
KINDS = ('CCZ', 'CSWAP')


def main():
    hdr, ops = sim.parse(sys.argv[1])
    dep = pickle.load(open(sys.argv[2], 'rb'))
    n = len(ops)
    lanes = np.unique(np.concatenate([np.arange(1024), rng.choice(sim.NX, 3000, replace=False)]))
    w = lanes >> 6
    sh = (lanes & 63).astype(np.uint64)
    ones = (1 << len(lanes)) - 1

    def toint(v):
        return int.from_bytes(np.packbits(((v[w] >> sh) & np.uint64(1)).astype(np.uint8), bitorder='little').tobytes(),
                              'little')

    s = sim.Sim(39, 'rand', 1)
    hist = []
    masks = {}
    lvl = 0
    levels = []
    prev = True
    epoch = []
    for i, op in enumerate(ops):
        hist.append([toint(s.S[q]) for q in range(39)])
        levels.append(lvl)
        epoch.append(lvl == 0 and prev)
        if op[0] in ('CCX', 'CCZ', 'CSWAP'):
            masks[i] = toint(s.mask(op))
        nm = op[0]
        if nm == 'PUSH_CONDITION':
            lvl += 1
        elif nm == 'POP_CONDITION':
            lvl -= 1
        s.step(op)
        prev = not (nm in ('CX', 'X', 'SWAP', 'Z', 'CZ', 'Z_POW', 'NEG', 'CCZ', 'BIT_INVERT') and op[3] is None
                    and lvl == 0)
    print('history done', flush=True)
    def reads(o):
        if o[0] == 'CX':
            return {o[1][0]}
        if o[0] == 'X':
            return set()
        if o[0] == 'CCX':
            return {o[1][0], o[1][1]}
        return set(o[1])
    ref = [reads(o) for o in ops] if RELAX else [set(o[1]) for o in ops]
    found = 0
    for j, op in enumerate(ops):
        if op[0] not in KINDS:
            continue
        M = masks[j]
        H = hist[j]
        q = op[1]
        if op[0] == 'CCX':
            plist = [H[q[0]] & H[q[1]] & M]
        elif op[0] == 'CCZ':
            plist = [H[q[0]] & H[q[1]] & M, H[q[0]] & H[q[2]] & M, H[q[1]] & H[q[2]] & M]
        else:
            plist = [H[q[0]] & (H[q[1]] ^ H[q[2]]) & M]
        best = None
        for u in range(0, 39):
            if u in op[1]:
                continue
            k = j
            while k >= 0 and u not in ref[k]:
                k -= 1
            rs = k + 1
            k = j + 1
            bb = None
            while k < n and u not in ref[k]:
                if (dep[k] >> u) & 1:
                    bb = k
                    break
                k += 1
            if bb is None and k < n:
                continue
            aa = [a for a in range(rs, j + 1) if (dep[a] >> u) & 1]
            if not aa:
                continue
            a0 = aa[0]
            if best is None or a0 < best[1]:
                best = (u, a0, bb)
        if best is None:
            continue
        u, a0, bb = best
        # test epochs c in [a0, j-1] (latest first), features: wires except u (and except t? t may be used) & mask
        for c in range(j - 1, a0 - 1, -1):
            if not epoch[c]:
                continue
            feats = [hist[c][qq] & M for qq in range(39) if qq != u] + [M]
            B = reduce_basis(feats)
            sol = None
            for p in plist:
                sol = in_span(B, p)
                if sol is not None:
                    break
            if sol is not None:
                wires = [q for q in range(39) if q != u] + ['1']
                L = [wires[k] for k in range(len(wires)) if (sol >> k) & 1]
                if c == j - 1 or len(L) == 0:
                    pass
                found += 1
                print('CAND j=%d %s lvl=%d u=q%d a=%d b=%s c=%d L=%s' % (j, sim.op_text(op), levels[j], u, a0, bb, c, L),
                      flush=True)
                break
    print('done', found)


if __name__ == '__main__':
    main()
