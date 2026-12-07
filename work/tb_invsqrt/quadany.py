#!/usr/bin/env python3
"""quadany.py -- CCZ phase products (and CCX->CZ->HMR phase products) tested for QUADRATIC span of the wires at other
level-0 times (window around each target).  Sampled lanes (x<512 + random), numpy GF(2) elimination."""
import sys

import numpy as np

import sim

rng = np.random.default_rng(29)
NL = 2600


def gf2_rank_solve(A, ys):
    """A: (nfeat, nsamp) uint8; ys: list of (nsamp,) uint8.  Returns list of bool (y in row span of A)."""
    M = np.concatenate([A] + [y[None, :] for y in ys], axis=0).astype(np.uint8)
    nf = A.shape[0]
    # eliminate columns using feature rows only
    rows = M[:nf].copy()
    tgt = M[nf:].copy()
    r = 0
    ncol = rows.shape[1]
    piv_rows = []
    for col in range(ncol):
        if r >= nf:
            break
        nz = np.flatnonzero(rows[r:, col])
        if len(nz) == 0:
            continue
        k = r + nz[0]
        if k != r:
            rows[[r, k]] = rows[[k, r]]
        mask = rows[:, col].astype(bool)
        mask[r] = False
        rows[mask] ^= rows[r]
        tm = tgt[:, col].astype(bool)
        tgt[tm] ^= rows[r]
        piv_rows.append(col)
        r += 1
    # targets in span iff fully reduced to zero
    return [not t.any() for t in tgt], r


def main():
    hdr, ops = sim.parse(sys.argv[1])
    lanes = np.unique(np.concatenate([np.arange(512), rng.choice(sim.NX, NL - 512, replace=False)]))
    w = lanes >> 6
    sh = (lanes & 63).astype(np.uint64)

    def samp(v):
        return ((v[w] >> sh) & np.uint64(1)).astype(np.uint8)

    s = sim.Sim(39, 'rand', 1)
    lvl = 0
    states = {}
    targets = []
    prev = True
    for i, op in enumerate(ops):
        if lvl == 0 and prev and 13000 <= i <= 24621:
            states[i] = np.array([samp(s.S[q]) for q in range(39)])
        nm = op[0]
        if nm == 'CCZ':
            q = op[1]
            targets.append((i, samp(s.S[q[0]] & s.S[q[1]] & s.S[q[2]])))
        if nm == 'CCX' and i + 2 < len(ops) and ops[i + 1][0] == 'CZ' and ops[i + 2][0] == 'HMR' \
                and ops[i + 2][1][0] == op[1][2] and op[1][2] in ops[i + 1][1]:
            q = op[1]
            u = [x for x in ops[i + 1][1] if x != q[2]][0]
            targets.append((i, samp(s.S[q[0]] & s.S[q[1]] & s.S[u])))
        if nm == 'PUSH_CONDITION':
            lvl += 1
        elif nm == 'POP_CONDITION':
            lvl -= 1
        s.step(op)
        prev = not (nm in ('CX', 'X', 'SWAP', 'Z', 'CZ', 'Z_POW', 'NEG', 'CCZ', 'BIT_INVERT') and op[3] is None
                    and lvl == 0)
    print('epochs', len(states), 'targets', [t[0] for t in targets], flush=True)
    iu, ju = np.triu_indices(39, 1)
    for ti in sorted(states):
        near = [(j, y) for (j, y) in targets if abs(j - ti) <= 1200]
        if not near:
            continue
        S = states[ti]
        A = np.concatenate([np.ones((1, S.shape[1]), np.uint8), S, S[iu] & S[ju]], axis=0)
        ok, r = gf2_rank_solve(A, [y for _, y in near])
        for (j, _), k in zip(near, ok):
            if k:
                print('HIT target', j, sim.op_text(ops[j]), 'quadratic at time', ti, 'rank', r, flush=True)
    print('done')


if __name__ == '__main__':
    main()
