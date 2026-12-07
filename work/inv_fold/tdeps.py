"""(c): GF2 dependencies among the 10 T-class term functions (mask*value on lanes, random outcomes), together with
the 33 rotation functions and the constant.  S/Z gates only add even coefficients, so T terms can merge (with any
S/Z help) only along such mod-2 dependencies."""
from lanesim import LaneSim, sim, zclass
hdr, ops = sim.parse('v9.kmx')
s = LaneSim(nl=4096)
F = []
for i, op in enumerate(ops):
    if op[0] == 'Z_POW' and zclass(op[4]) != 'clifford':
        F.append(('T' if zclass(op[4]) == 't' else 'R', i + 1, s.W[op[1][0]] & s.mask(op)))
    s.step(op, i)
vecs = [('1', 0, s.ones)] + F
B = {}
deps = []
for k, (kind, i, f) in enumerate(vecs):
    c = 1 << k
    while f:
        h = f.bit_length() - 1
        if h not in B: B[h] = (f, c); break
        f ^= B[h][0]; c ^= B[h][1]
    if not f:
        deps.append([(vecs[j][0], vecs[j][1]) for j in range(len(vecs)) if c >> j & 1])
print('terms', len(F), 'T', sum(1 for x in F if x[0] == 'T'))
for d in deps: print('dependency:', d)
