"""affall.py -- affine-only eviction test on ALL cold intervals covering peaks (cost-0 evictions)."""
import sys, pickle, numpy as np, sim, span
circ, busyp, snapp, outp = sys.argv[1:5]
NT = int(sys.argv[5]) if len(sys.argv) > 5 else 6
h, ops = sim.parse(circ); nq = sim.nqubits(h, ops)
busy = np.load(busyp); d = np.load(snapp)
init, wid, val = d['init'], d['wid'], d['val']
ones = (1 << (len(d['xs']) * 3)) - 1
ints, cnt, W = span.cold_intervals(ops, busy, nq)
need = {}
for k, (npk, q, a, b, p0, p1) in enumerate(ints):
    t1s = sorted(set(np.linspace(a, p0 - 1, min(NT, p0 - a)).astype(int))) if p0 > a else []
    t2s = sorted(set(np.linspace(p1 + 1, b - 1, min(NT, b - 1 - p1)).astype(int))) if b - 1 > p1 else []
    for t in t1s: need.setdefault(t, []).append((k, 1))
    for t in t2s: need.setdefault(t, []).append((k, 2))
print('intervals', len(ints), 'times', len(need), flush=True)
ok = [[None, None] for _ in ints]
n = 0
for t, vecs in span.states_at(init, wid, val, list(need)):
    # one elimination gives all wires in span of others: null space of [vecs, ones]
    B = span.Basis(); deps = []
    for q in range(nq):
        if vecs[q] == 0: continue
        r, c = B.reduce(vecs[q], 1 << q)
        if r: B.piv[r & -r] = (r, c)
        else: deps.append(c)
    r, c = B.reduce(ones, 1 << nq)
    if not r: deps.append(c)
    # wires in span of others = wires appearing in some dependency
    inspan = 0
    for c in deps: inspan |= c
    for k, side in need[t]:
        w = ints[k][1]
        if (inspan >> w) & 1 and ok[k][side - 1] is None:
            ok[k][side - 1] = t
    n += 1
    if n % 2000 == 0: print(n, flush=True)
res = [(ints[k], ok[k]) for k in range(len(ints)) if ok[k][0] is not None and ok[k][1] is not None]
pickle.dump(dict(ints=ints, ok=ok), open(outp, 'wb'))
peak = cnt == W
cov = np.zeros(len(ops), bool)
for (npk, q, a, b, p0, p1), (t1, t2) in res:
    cov[t1 + 1:t2 + 1] = True
print('affine-evictable intervals', len(res), 'peak ops covered', int((cov & peak).sum()), 'of', int(peak.sum()))
