"""sem36.py T1 T2 ... -- best single-bit semantic match of every busy wire (zero mode, sample lanes).
Candidates: bits of n, k, s_j = isqrt(n*4^j) (j=0..4), r_j = n*4^j - s_j^2, y_e = floor(2^e/sqrt n) (e=30..52)."""
import sys, math, numpy as np
from sim75 import parse, Sim, sample_x
h, ops = parse('base_c.kmx')
times = sorted(int(t) for t in sys.argv[1:])
mode = 'zero'
xs = sample_x(4000, seed=31)
def norm(x):
    k = 0
    while x << (2 * k) < (1 << 20): k += 1
    return x << (2 * k), k
nk = [norm(int(x)) for x in xs]
n = np.array([a for a, b in nk], dtype=object); k = np.array([b for a, b in nk])
cands = {}
def addint(name, vals, nb):
    for b in range(nb): cands['%s[%d]' % (name, b)] = np.array([(int(v) >> b) & 1 for v in vals], np.uint8)
addint('n', n, 23); addint('k', k, 4)
for j in range(5):
    s = [math.isqrt(int(v) << (2 * j)) for v in n]
    addint('s%d' % j, s, 16); addint('r%d' % j, [(int(v) << (2 * j)) - a * a for v, a in zip(n, s)], 18)
for e in range(30, 53, 2):
    addint('y%d' % e, [math.isqrt((1 << (2 * e)) // int(v)) for v in n], 30)
names = list(cands); C = np.stack([cands[c] for c in names])
sim = Sim(xs, 37, mode, 0)
ti = 0
for i, op in enumerate(ops):
    sim.step(i, op)
    if ti < len(times) and i == times[ti]:
        ti += 1
        out = []
        for q in range(37):
            v = sim.unpack(sim.S[q]).astype(np.uint8)
            if not v.any(): continue
            dis = (C != v).mean(1); dis2 = (C == v).mean(1)
            a, b = dis.argmin(), dis2.argmin()
            if dis[a] <= dis2[b]: out.append('w%d=%s(%.3f)' % (q, names[a], dis[a]))
            else: out.append('w%d=~%s(%.3f)' % (q, names[b], dis2[b]))
        print(i, ' '.join(out), flush=True)
