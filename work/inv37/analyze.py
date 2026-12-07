#!/usr/bin/env python3
"""analyze.py -- per Toffoli-like gate span tests on the reachable states (per-lane random outcomes).

A: product in affine span of all wires (on active lanes)           -> CX network (0 Toffoli)
B: CCX target value AFTER the gate in affine span of the OTHER wires -> HMR erase + CZ fix + CX recompute
   CSWAP: same via the CX-CCX-CX decomposition (both orientations)
Q: CCZ product in quadratic span                                    -> CZ/Z network
Prints sites with active fraction.
"""
import sys
import time

import numpy as np

import sim

rng = np.random.default_rng(7)
NS = 2500


def gather(vecs, idx):
    """vecs: (k, W) -> list of python ints, bit j = value at lane idx[j]."""
    w = idx >> 6
    sh = (idx & 63).astype(np.uint64)
    bits = ((vecs[:, w] >> sh) & np.uint64(1)).astype(np.uint8)
    out = []
    for row in bits:
        out.append(int.from_bytes(np.packbits(row, bitorder='little').tobytes(), 'little'))
    return out


def solve(feats, target):
    """GF(2): find subset of feats (python ints) XOR-ing to target. Returns list of indices or None."""
    basis = []  # (pivot bit, vec, combo set as int)
    for i, f in enumerate(feats):
        c = 1 << i
        for p, v, cc in basis:
            if (f >> p) & 1:
                f ^= v
                c ^= cc
        if f:
            p = f.bit_length() - 1
            basis.append((p, f, c))
    t = target
    c = 0
    for p, v, cc in basis:
        if (t >> p) & 1:
            t ^= v
            c ^= cc
    if t:
        return None
    return [i for i in range(len(feats)) if (c >> i) & 1]


def active_idx(m):
    bitsarr = sim.unpack(m)
    idx = np.flatnonzero(bitsarr)
    return idx


def span_test(S, mask, target_vec, exclude, idx_s):
    """Is target_vec == affine combination of wires (not in exclude) on lanes where mask=1? returns combo or None."""
    nq = S.shape[0]
    wires = [w for w in range(nq) if w not in exclude]
    vecs = np.vstack([S[wires], sim.PADMASK[None, :], target_vec[None, :]])
    g = gather(vecs, idx_s)
    sol = solve(g[:-1], g[-1])
    if sol is None:
        return None
    acc = np.zeros(sim.W, np.uint64)
    for i in sol:
        acc ^= vecs[i]
    d = (acc ^ target_vec) & mask & sim.PADMASK
    if d.any():
        return 'fail-full'
    return [('1' if i == len(wires) else wires[i]) for i in sol]


def main():
    hdr, ops = sim.parse(sys.argv[1])
    mode = sys.argv[2] if len(sys.argv) > 2 else 'rand'
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    s = sim.Sim(39, mode, seed)
    res = []
    t0 = time.time()

    def hook(i, s):
        op = ops[i]
        if op[0] not in sim.TOF:
            return
        m = s.mask(op)
        frac = sim.popcount(m) / sim.NX
        if frac == 0:
            res.append((i, 'NEVER-ACTIVE', frac, None))
            return
        idx = active_idx(m)
        idx_s = idx if len(idx) <= NS else np.sort(rng.choice(idx, NS, replace=False))
        S = s.S
        q = op[1]
        if op[0] == 'CCX':
            a, b, t = q
            p = S[a] & S[b]
            r = span_test(S, m, p, set(), idx_s)
            if isinstance(r, list):
                res.append((i, 'A', frac, r))
            ta = S[t] ^ p
            r = span_test(S, m, ta, {t}, idx_s)
            if isinstance(r, list):
                res.append((i, 'B', frac, r))
        elif op[0] == 'CSWAP':
            c, x, y = q
            p = S[c] & (S[x] ^ S[y])
            r = span_test(S, m, p, set(), idx_s)
            if isinstance(r, list):
                res.append((i, 'A', frac, r))
            # orientation 1: x' = x^y kept, target y ; new y = y ^ p, features: others + c + (x^y)
            for tgt, oth in ((y, x), (x, y)):
                S2 = S.copy()
                S2[oth] = S[x] ^ S[y]
                tv = S[tgt] ^ p
                r = span_test(S2, m, tv, {tgt}, idx_s)
                if isinstance(r, list):
                    res.append((i, 'B-cswap-t%d' % tgt, frac, r))
        elif op[0] == 'CCZ':
            a, b, c = q
            p = S[a] & S[b] & S[c]
            r = span_test(S, m, p, set(), idx_s)
            if isinstance(r, list):
                res.append((i, 'A', frac, r))
        if res and res[-1][0] == i:
            print(i, sim.op_text(op), res[-1][1:], flush=True)

    s.run(ops, hook=hook)
    print('done %.1fs; sites %d' % (time.time() - t0, len(res)))


if __name__ == '__main__':
    main()
