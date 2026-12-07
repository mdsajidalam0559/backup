"""Idea (a): at every moment after 32437 in ANY condition context (mask m), with forced lanes c1=c2=c3=1, test on the
m-lanes: (i) some wire holds exactly p_j / v_j*p_j (or complement); (ii) p_j in affine span; (iii) v_j*p_j in the
single-moment quadratic span (i.e. one CZ/Z layer there gives the gadget's full phase on those lanes)."""
from lanesim import LaneSim, sim
FORCE = {7811: 0, 8156: 0, 32436: 1}
class FSim(LaneSim):
    cur = -1
    def rand(self):
        r = super().rand()
        if self.cur in FORCE:
            return self.ones if FORCE[self.cur] else 0
        return r
    def step(self, op, i=None):
        self.cur = i
        super().step(op, i)
hdr, ops = sim.parse('v9.kmx')
s = FSim(nl=4096)
T = {}
for i, op in enumerate(ops[:35300]):
    if i == 32660: T['v1'] = s.W[5]
    if i == 32661: T['a1'] = s.W[13]
    if i == 32662: T['b1'] = s.W[14]
    if i == 34339: T['v2'] = s.W[13]
    if i == 34340: T['a2'] = s.W[20]
    if i == 34341: T['b2'] = s.W[26]
    if i == 35288: T['a3'] = s.W[26]
    if i == 35289: T['b3'] = s.W[13]
    s.step(op, i)
p = {1: T['a1'] & T['b1'], 2: T['a2'] & T['b2'], 3: T['a3'] & T['b3']}
f = {1: T['v1'] & p[1], 2: T['v2'] & p[2]}
def red(B, x):
    while x:
        h = x.bit_length() - 1
        if h not in B: return x
        x ^= B[h]
    return 0
def mk(vs):
    B = {}
    for x in vs:
        x = red(B, x)
        if x: B[x.bit_length() - 1] = x
    return B
s = FSim(nl=4096)
last = None; hits = []
for i, op in enumerate(ops):
    if i >= 32437:
        m = s.stack[-1]
        nm = bin(m).count('1')
        key = (m, tuple(s.W[:37]))
        if key != last and nm >= 1200:
            last = key
            W = [w & m for w in s.W[:37]]
            for j in (1, 2, 3):
                pj = p[j] & m
                if any(w == pj or w == pj ^ m for w in W): hits.append((i + 1, nm, 'wire=p%d' % j))
                if j < 3 and any(w == f[j] & m or w == (f[j] & m) ^ m for w in W): hits.append((i + 1, nm, 'wire=vp%d' % j))
            B = mk(W + [m])
            for j in (1, 2, 3):
                if red(B, p[j] & m) == 0: hits.append((i + 1, nm, 'p%d affine' % j))
            Q = mk(W + [m] + [W[a] & W[b] for a in range(37) for b in range(a + 1, 37)])
            for j in (1, 2):
                if red(Q, f[j] & m) == 0: hits.append((i + 1, nm, 'vp%d quad' % j))
    s.step(op, i)
print('hits', len(hits)); print(hits[:50])
