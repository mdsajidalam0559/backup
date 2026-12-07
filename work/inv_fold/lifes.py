"""For gadget-related values (v, v^p, p, a', b', s, MAJ), list top-level time ranges where each is in the affine span."""
import sys
from lanesim import LaneSim, sim, popc
hdr, ops = sim.parse('v9.kmx')
NL = 2048
GAD = {1: dict(s=32660, a=(32661, 13), b=(32662, 14), v=(32660, 5), post=(32675, 5)),
       2: dict(s=34339, a=(34340, 20), b=(34341, 26), v=(34339, 13), post=(34356, 13)),
       3: dict(s=35285, a=(35288, 26), b=(35289, 13), v=(35285, 18), post=(35286, 13))}
s = LaneSim(nl=NL); T = {}
for i, op in enumerate(ops[:35400]):
    for k, g in GAD.items():
        for nm in ('a', 'b', 'v', 'post'):
            if i == g[nm][0]: T.setdefault(k, {})[nm] = s.W[g[nm][1]]
    s.step(op, i)
targets = {}
for k, d in T.items():
    targets['g%d.v' % k] = d['v']; targets['g%d.p' % k] = d['a'] & d['b']
    targets['g%d.post' % k] = d['post']; targets['g%d.a' % k] = d['a']; targets['g%d.b' % k] = d['b']
    targets['g%d.v^p' % k] = d['v'] ^ (d['a'] & d['b'])
def basis_of(ws, ones):
    B = {}
    for f in list(ws) + [ones]:
        while f:
            p = f.bit_length() - 1
            b = B.get(p)
            if b is None: B[p] = f; break
            f ^= b
    return B
def inspan(B, f):
    while f:
        p = f.bit_length() - 1
        b = B.get(p)
        if b is None: return False
        f ^= b
    return True
s = LaneSim(nl=NL)
runs = {k: [] for k in targets}; cur = {k: None for k in targets}
lastkey = None
for i, op in enumerate(ops):
    if len(s.stack) == 1:
        key = tuple(s.W[:37])
        if key != lastkey:
            lastkey = key
            B = basis_of(key, s.ones)
            for k, f in targets.items():
                ins = inspan(B, f)
                if ins and cur[k] is None: cur[k] = i
                if not ins and cur[k] is not None: runs[k].append((cur[k], i)); cur[k] = None
    s.step(op, i)
for k in targets:
    if cur[k] is not None: runs[k].append((cur[k], len(ops)))
    r = runs[k]
    print(k, len(r), r[:12], '...' if len(r) > 12 else '')
