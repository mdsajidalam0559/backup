"""g = value of q18 measured at op 32437 (1-based). Where is g in the affine span (top-level)? and where is g in the
quadratic span of the OTHER wires (MBU-erasable for free)?"""
from lanesim import LaneSim, sim, popc
hdr, ops = sim.parse('v9.kmx')
s = LaneSim(nl=4096)
for i, op in enumerate(ops[:32436]): s.step(op, i)
g = s.W[18]
print('P(g)=%.3f' % (popc(g) / s.n))
def red(B, f):
    while f:
        p = f.bit_length() - 1
        if p not in B: return f
        f ^= B[p]
    return 0
def mk(vs):
    B = {}
    for f in vs:
        f = red(B, f)
        if f: B[f.bit_length() - 1] = f
    return B
s = LaneSim(nl=4096)
last = None; runs = []; cur = None; qruns = []; qcur = None
for i, op in enumerate(ops[:32437]):
    if len(s.stack) == 1:
        key = tuple(s.W[:37])
        if key != last:
            last = key
            B = mk(list(key) + [s.ones])
            ins = red(B, g) == 0
            if ins and cur is None: cur = i + 1
            if not ins and cur is not None: runs.append((cur, i + 1)); cur = None
            # wire holding g exactly?
            hold = [q for q in range(37) if key[q] == g]
            qin = False
            if hold:
                h = hold[0]
                oth = [key[q] for q in range(37) if q != h]
                Q = mk(oth + [s.ones] + [oth[a] & oth[b] for a in range(36) for b in range(a + 1, 36)])
                qin = red(Q, g) == 0
            if qin and qcur is None: qcur = i + 1
            if not qin and qcur is not None: qruns.append((qcur, i + 1)); qcur = None
    s.step(op, i)
print('g in affine span runs:', runs, cur)
print('g on a wire AND quadratic in the other wires:', qruns, qcur)
