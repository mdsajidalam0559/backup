#!/usr/bin/env python3
"""fold_quad.py -- GF2 test: is a Z-type phase target (-1)^{c*g} realizable with Clifford CZ/Z placed at
(possibly several) moments in a window?  Realizable set = GF2 span over moments t in [lo,hi) of
{ m_t * w_i * w_j , m_t * w_i, m_t } (m_t = condition context mask at t), restricted to lanes with c=1.

usage: fold_quad.py LO HI [NL]
Targets: gadget 1/2 full net phase g = v*p (v = CCX target before, p = product of the two T wires).
"""
import sys
import time

from lanesim import LaneSim, sim, popc

LO, HI = int(sys.argv[1]), int(sys.argv[2])
NL = int(sys.argv[3]) if len(sys.argv) > 3 else 8192
TOPONLY = int(sys.argv[4]) if len(sys.argv) > 4 else 1
hdr, ops = sim.parse('/home/sajid/Work/google_quantum_ai/work/inv_fold/v9.kmx')

# 0-based op indices: T wires snap at the first T op; v snap at S(v) op; c = mask at that op.
GAD = {1: dict(s=32660, a=(32661, 13), b=(32662, 14), v=(32660, 5)),
       2: dict(s=34339, a=(34340, 20), b=(34341, 26), v=(34339, 13))}

s = LaneSim(nl=NL)
tg = {}
for i, op in enumerate(ops[:max(g['s'] for g in GAD.values()) + 5]):
    for k, g in GAD.items():
        if i == g['s']:
            tg[k] = dict(c=s.mask(op), v=s.W[g['v'][1]])
        if i == g['a'][0]:
            tg[k]['a'] = s.W[g['a'][1]]
        if i == g['b'][0]:
            tg[k]['b'] = s.W[g['b'][1]]
    s.step(op, i)
for k, d in tg.items():
    d['g'] = d['v'] & d['a'] & d['b'] & d['c']
    print('gadget', k, 'P(c)=%.3f  P(g|c)=%.4f' % (popc(d['c']) / s.n, popc(d['g']) / popc(d['c'])))

# pass 2: generators in window
s = LaneSim(nl=NL)
gens = set()
t0 = time.time()
dirty = set(range(37))
ctx_changed = True
for i, op in enumerate(ops):
    if i >= HI:
        break
    if i >= LO and (len(s.stack) == 1 or not TOPONLY):
        m = s.stack[-1]
        if ctx_changed:
            dirty = set(range(37))
        if dirty:
            W = s.W
            for q in dirty:
                wq = W[q] & m
                gens.add(wq)
                for j in range(37):
                    gens.add(wq & W[j])
            gens.add(m)
        dirty = set()
        ctx_changed = False
    nm = op[0]
    if nm in ('PUSH_CONDITION', 'POP_CONDITION'):
        ctx_changed = True
    elif nm in ('CX', 'X', 'CCX', 'HMR', 'R'):
        dirty.add(op[1][-1] if nm != 'HMR' else op[1][0])
        if op[3] is not None:
            ctx_changed = True
    elif nm in ('SWAP', 'CSWAP'):
        dirty.update(op[1][-2:])
    s.step(op, i)
gens.discard(0)
print('generators', len(gens), '[%.1fs]' % (time.time() - t0), flush=True)

for k, d in tg.items():
    C = d['c']
    basis = {}
    rank = 0
    for gv in gens:
        f = gv & C
        while f:
            p = f.bit_length() - 1
            b = basis.get(p)
            if b is None:
                basis[p] = f
                rank += 1
                break
            f ^= b
    f = d['g']
    while f:
        p = f.bit_length() - 1
        b = basis.get(p)
        if b is None:
            break
        f ^= b
    print('gadget %d: rank %d of %d c-lanes; target %s [%.1fs]' % (
        k, rank, popc(C), 'IN SPAN' if f == 0 else 'not in span', time.time() - t0), flush=True)
