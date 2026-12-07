"""Necessary condition: is p (CS product) in the GF2 union span of all wire values over moments in [LO,HI)?"""
import sys, time
from lanesim import LaneSim, sim, popc
LO, HI, NL = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
hdr, ops = sim.parse('v9.kmx')
GAD = {1: (32660, (32661, 13), (32662, 14), 5), 2: (34339, (34340, 20), (34341, 26), 13), 3: (35285, (35288, 26), (35289, 13), None)}
s = LaneSim(nl=NL); tg = {}
for i, op in enumerate(ops[:35300]):
    for k, (si, a, b, v) in GAD.items():
        if i == si: tg[k] = {'c': s.mask(op), 'v': s.W[v] if v is not None else 0}
        if i == a[0]: tg[k]['a'] = s.W[a[1]]
        if i == b[0]: tg[k]['b'] = s.W[b[1]]
    s.step(op, i)
s = LaneSim(nl=NL); basis = {}; seen = set()
def ins(f):
    while f:
        p = f.bit_length() - 1
        b = basis.get(p)
        if b is None: basis[p] = f; return
        f ^= b
def red(f):
    while f:
        p = f.bit_length() - 1
        b = basis.get(p)
        if b is None: return f
        f ^= b
    return 0
ins(s.ones)
for i, op in enumerate(ops[:HI]):
    if i >= LO:
        for w in s.W[:37]:
            if w not in seen: seen.add(w); ins(w)
    s.step(op, i)
print('union lin rank', len(basis), 'lanes', s.n)
for k, d in tg.items():
    p = d['a'] & d['b']
    print('gadget', k, 'p in union span:', red(p) == 0, ' (on all lanes; c-independent)')
