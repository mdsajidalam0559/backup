#!/usr/bin/env python3
"""spanscan.py -- for every Toffoli-like gate, test whether a needed AND of two of its controls lies in the GF(2)
span of the current wire values (+ constant 1), on executed lanes, across several HMR outcome draws.
CCX(a,b,t): a&b in span  -> CNOTs (saves 1 Toffoli).
CCZ(a,b,c): any pairwise AND in span -> CZs (saves 1).
CSWAP(c,a,b): c&(a^b) in span -> CNOT-swap (saves 1).
Lanes from several modes are concatenated (each mode a separate Sim run, hook collects vectors per op)."""
import sys
import numpy as np
from sim75 import parse, Sim, sample_x, TOF, op_text

h, ops = parse(sys.argv[1] if len(sys.argv) > 1 else 'base.kmx')
xs = sample_x(1 << 11, seed=3)
modes = (('rand', 1), ('rand', 2), ('zero', 0), ('one', 0))
tofi = [i for i, o in enumerate(ops) if o[0] in TOF]
want = set(tofi)
store = {i: [] for i in tofi}   # per op: list over modes of (wires (37,W) masked, mask)
for mode, seed in modes:
    s = Sim(xs, 37, mode, seed)

    def hook(i, sm):
        if i in want:
            op = ops[i]
            m = sm.stack[-1] if op[3] is None else sm.stack[-1] & sm.bit(op[3])
            store[i].append((sm.S.copy(), (m & sm.pad).copy()))
    s.run(ops, hook=hook)


def toint(vecs, mask):
    # pack only executed lanes: build python ints from selected bits
    sel = np.unpackbits(mask.view(np.uint8), bitorder='little').astype(bool)
    out = []
    for v in vecs:
        b = np.unpackbits(v.view(np.uint8), bitorder='little')[sel]
        out.append(int.from_bytes(np.packbits(b, bitorder='little').tobytes(), 'little'))
    return out, int(sel.sum())


def in_span(basis_vecs, target):
    piv = {}
    for v in basis_vecs:
        while v:
            hb = v.bit_length() - 1
            if hb in piv:
                v ^= piv[hb]
            else:
                piv[hb] = v
                break
    t = target
    while t:
        hb = t.bit_length() - 1
        if hb not in piv:
            return False
        t ^= piv[hb]
    return True


hits = []
for i in tofi:
    op = ops[i]
    # concatenate lanes of all modes
    Ss = [st[0] for st in store[i]]
    ms = [st[1] for st in store[i]]
    allw = np.concatenate(Ss, axis=1)
    allm = np.concatenate(ms)
    if not allm.any():
        continue
    ones = np.full(allw.shape[1], np.uint64(0xFFFFFFFFFFFFFFFF), np.uint64)
    vecs = list(allw) + [ones]
    if op[0] == 'CCX':
        a, b, t = op[1]
        targets = {'a&b': allw[a] & allw[b]}
        excl = {t}
    elif op[0] == 'CCZ':
        a, b, c = op[1]
        targets = {'a&b': allw[a] & allw[b], 'a&c': allw[a] & allw[c], 'b&c': allw[b] & allw[c]}
        excl = set()
    else:
        c, a, b = op[1]
        targets = {'c&(a^b)': allw[c] & (allw[a] ^ allw[b])}
        excl = set()
    ivecs, n = toint([v for k, v in enumerate(vecs) if k not in excl] , allm)
    for name, tv in targets.items():
        (ti,), _ = toint([tv], allm)
        if in_span(ivecs, ti):
            hits.append((i, name))
            print('HIT', i, op_text(op), name, 'lanes', n, flush=True)
print('hits', len(hits))
