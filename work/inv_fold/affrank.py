from lanesim import LaneSim, sim
hdr, ops = sim.parse('v9.kmx')
s = LaneSim(nl=4096)
def deps(ws, ones):
    B = {}; out = []
    for k, f in enumerate(list(ws) + [ones]):
        c = 1 << k
        while f:
            p = f.bit_length() - 1
            if p not in B: B[p] = (f, c); break
            f ^= B[p][0]; c ^= B[p][1]
        if not f: out.append([j for j in range(38) if c >> j & 1])
    return out
for i, op in enumerate(ops):
    if 32644 <= i <= 32700 or 34325 <= i <= 34360 or 35270 <= i <= 35300:
        d = deps(s.W[:37], s.ones)
        if d: print(i + 1, sim.op_text(op)[:26].ljust(26), 'deps', d)
    s.step(op, i)
print('done')
