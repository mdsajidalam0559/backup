import numpy as np, sys
sys.path.insert(0,'../inv37'); import sim
h, ops = sim.parse('v9.kmx')
s = sim.Sim(37, 'zero', 1)
F = []
for i, op in enumerate(ops[:17700]):
    if op[0] == 'Z_POW' and 13000 < i < 17700:
        F.append((i + 1, s.S[op[1][0]].copy() & sim.PADMASK))
    s.step(op)
toint = lambda v: int.from_bytes(v.tobytes(), 'little')
w = [f for i, f in F if i == 16640][0]
basis = {}
def red(f, ins=False):
    while f:
        p = f.bit_length() - 1
        b = basis.get(p)
        if b is None:
            if ins: basis[p] = f
            return f
        f ^= b
    return 0
red(toint(sim.PADMASK), True)
for i, f in F:
    if i != 16640: red(toint(f), True)
print('rank of rotation fns + 1:', len(basis))
print('w in GF2 span:', red(toint(w)) == 0)
# real linear span
A = np.stack([np.ones(sim.NX)] + [sim.unpack(f).astype(float) for i, f in F if i != 16640], 1)
y = sim.unpack(w).astype(float)
sol, res, rk, sv = np.linalg.lstsq(A, y, rcond=None)
print('real lstsq residual', float(np.abs(A @ sol - y).max()), 'rank', rk)
