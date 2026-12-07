"""Express each gadget condition c_j (lanes) as XOR of HMR outcome vectors (GF2 solve on lanes)."""
from lanesim import LaneSim, sim, popc
hdr, ops = sim.parse('v9.kmx')
s = LaneSim(nl=4096)
outs = []
C = {}
orig_rand = s.rand
def rec():
    r = orig_rand(); outs.append(r); return r
s.rand = rec
hmr_op = []
for i, op in enumerate(ops):
    if op[0] == 'HMR': hmr_op.append((i + 1, sim.op_text(op), len(s.stack) - 1))
    if i + 1 in (32661, 34340, 35286):
        C[i + 1] = s.mask(op)
    s.step(op, i)
# GF2 solve
for g, c in C.items():
    basis = {}
    for k, r in enumerate(outs):
        m = s.ones  # outcome vectors are r & mask; use the recorded raw r masked? recompute masked below
    # rerun to get masked outcomes
masked = []
s2 = LaneSim(nl=4096)
it = iter(outs)
def rec2():
    return next(it)
s2.rand = rec2
for i, op in enumerate(ops):
    if op[0] == 'HMR':
        m = s2.mask(op)
        s2.step(op, i)
        masked.append(s2.bits[op[2]] & m)
    else:
        s2.step(op, i)
for g, c in C.items():
    basis = {}
    for k, r in enumerate(masked):
        f, comb = r, 1 << k
        while f:
            p = f.bit_length() - 1
            b = basis.get(p)
            if b is None: basis[p] = (f, comb); break
            f ^= b[0]; comb ^= b[1]
    f, comb = c, 0
    while f:
        p = f.bit_length() - 1
        b = basis.get(p)
        if b is None: break
        f ^= b[0]; comb ^= b[1]
    ks = [k for k in range(len(masked)) if comb >> k & 1]
    print('gadget at', g, 'solved' if f == 0 else 'NOT solved', [hmr_op[k] for k in ks])
