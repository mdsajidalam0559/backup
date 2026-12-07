#!/usr/bin/env python3
"""quadany2.py -- Z-type phase gadgets tested for QUADRATIC span (1, wires, wire pairs) of the wires at other level-0
times.  Targets: CCZ products, CCX->CZ->HMR products (a*b*u), and any CCX whose target is read only by Z/CZ before an
HMR (phase function computed by deleting the CCX and its HMR kick: see gadget()).  Python-int GF(2) on sampled lanes.
Usage: quadany2.py circuit.kmx"""
import sys
import time

import numpy as np

import sim
from anytime import reduce_basis, in_span

rng = np.random.default_rng(31)
NL = 2600


def main():
    hdr, ops = sim.parse(sys.argv[1])
    global GAD
    GAD = {}
    from windows import reads_writes
    for i, op in enumerate(ops):
        if op[0] != 'CCX':
            continue
        t = op[1][2]
        for j in range(i + 1, len(ops)):
            o = ops[j]
            r, wr = reads_writes(o)
            if t not in r and t not in wr:
                continue
            if (o[0] == 'CX' and o[1][1] == t) or o[0] in ('X', 'Z', 'CZ'):
                continue
            if o[0] == 'HMR':
                GAD[i] = j
            break
    n = len(ops)
    lanes = np.unique(np.concatenate([np.arange(512), rng.choice(sim.NX, NL - 512, replace=False)]))
    w = lanes >> 6
    sh = (lanes & 63).astype(np.uint64)
    ones = (1 << len(lanes)) - 1

    def toint(v):
        bits = ((v[w] >> sh) & np.uint64(1)).astype(np.uint8)
        return int.from_bytes(np.packbits(bits, bitorder='little').tobytes(), 'little')

    # bit write times
    bitw = {}
    for i, op in enumerate(ops):
        if op[0] in ('HMR', 'BIT_INVERT', 'BIT_STORE0', 'BIT_STORE1'):
            bitw.setdefault(op[2], []).append(i)

    s = sim.Sim(39, 'rand', 1)
    lvl = 0
    epochs = []
    targets = []   # (j, kind, value, lo, hi)
    prev = True
    for i, op in enumerate(ops):
        if lvl == 0 and prev:
            epochs.append((i, [toint(s.S[q]) for q in range(39)]))
        nm = op[0]
        tv = None
        if i in GAD:
            h = GAD[i]
            c = sim.Sim(39, 'zero')
            c.S = s.S.copy(); c.P = np.zeros(sim.W, np.uint64)
            d = sim.Sim(39, 'zero')
            d.S = s.S.copy(); d.P = np.zeros(sim.W, np.uint64)
            for k in range(i, h + 1):
                o = list(ops[k]); o[3] = None
                c.step(o)
                if k != i:
                    d.step(o)
            tv = toint(c.P ^ d.P)
            kind = 'GADGET-F'
            if op[3] is not None:
                ws = bitw.get(op[3], [])
                before = [t for t in ws if t < i]
                after = [t for t in ws if t > i]
                targets.append((i, kind, tv, (before[-1] + 1) if before else 0, after[0] if after else n))
            tv = None
        elif nm == 'CCZ':
            q = op[1]
            tv = toint(s.S[q[0]] & s.S[q[1]] & s.S[q[2]])
            kind = 'CCZ'
        elif nm == 'CCX' and i + 2 < n and ops[i + 1][0] == 'CZ' and ops[i + 2][0] == 'HMR' \
                and ops[i + 2][1][0] == op[1][2] and op[1][2] in ops[i + 1][1]:
            q = op[1]
            u = [x for x in ops[i + 1][1] if x != q[2]][0]
            tv = toint(s.S[q[0]] & s.S[q[1]] & s.S[u])
            kind = 'CCX-CZ-HMR'
        if tv is not None:
            lo, hi = 0, n
            if op[3] is not None:
                ws = bitw.get(op[3], [])
                before = [t for t in ws if t < i]
                after = [t for t in ws if t > i]
                lo = (before[-1] + 1) if before else 0
                hi = after[0] if after else n
            if lvl:
                lo, hi = i, i  # inside a block: skip
            targets.append((i, kind, tv, lo, hi))
        if nm == 'PUSH_CONDITION':
            lvl += 1
        elif nm == 'POP_CONDITION':
            lvl -= 1
        s.step(op)
        prev = not (nm in ('CX', 'X', 'SWAP', 'Z', 'CZ', 'Z_POW', 'NEG', 'CCZ', 'BIT_INVERT') and op[3] is None
                    and lvl == 0)
    print('epochs', len(epochs), 'targets', [(t[0], t[1], t[3], t[4]) for t in targets], flush=True)
    t0 = time.time()
    iu, ju = np.triu_indices(39, 1)
    hits = {}
    for k, (ti, W) in enumerate(epochs):
        live = [t for t in targets if t[3] <= ti <= t[4] and abs(ti - t[0]) > 2 and abs(ti - t[0]) < 3000]
        if not live:
            continue
        feats = [ones] + W + [W[a] & W[b] for a, b in zip(iu.tolist(), ju.tolist())]
        B = reduce_basis(feats)
        for (j, kind, tv, lo, hi) in live:
            c = in_span(B, tv)
            if c is not None:
                hits.setdefault(j, []).append(ti)
                if len(hits[j]) <= 3:
                    print('HIT', j, kind, sim.op_text(ops[j]), 'at time', ti, 'nterms', bin(c).count('1'), flush=True)
        if k % 500 == 0:
            print('epoch', k, ti, '%.0fs' % (time.time() - t0), flush=True)
    print('done', {j: len(v) for j, v in hits.items()})


if __name__ == '__main__':
    main()
