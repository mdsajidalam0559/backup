#!/usr/bin/env python3
"""span.py -- eviction candidates: cold intervals of a wire that cover peak ops, whose value is in the affine or
quadratic span of the other wires near both ends.

Inputs: canonical circuit (base_c.kmx), its busy map (busy_c.npy) and the sampled-lane change log (snap_c.npz).
Output: pickle list of candidates (w, a, b, npk, t1 list ok, t2 options with cost).
usage: span.py CIRC.kmx BUSY.npy SNAP.npz OUT.pkl [maxcand]
"""
import pickle
import sys
from itertools import combinations

import numpy as np

import sim


class Basis:
    """GF(2) span of python-int vectors, with combination tracking."""

    def __init__(self):
        self.piv = {}  # lowbit -> (vec, comb)

    def reduce(self, v, c=0):
        piv = self.piv
        while v:
            p = v & -v
            e = piv.get(p)
            if e is None:
                return v, c
            v ^= e[0]
            c ^= e[1]
        return 0, c

    def add(self, v, c):
        r, rc = self.reduce(v, c)
        if r:
            self.piv[r & -r] = (r, rc)
            return True
        return False


def states_at(init, wid, val, times):
    """yield (t, list of python ints per wire) for sorted times (state after op t)."""
    nq = init.shape[0]
    cur = [int.from_bytes(init[q].tobytes(), 'little') for q in range(nq)]
    ti = 0
    times = sorted(set(times))
    for i in range(wid.shape[0]):
        for j in range(3):
            q = wid[i, j]
            if q >= 0:
                cur[q] = int.from_bytes(val[i, j].tobytes(), 'little')
        while ti < len(times) and times[ti] == i:
            yield i, list(cur)
            ti += 1
        if ti >= len(times):
            return


def affine_member(vecs, w, ones):
    """is vecs[w] in span(vecs[others], 1)? returns combination mask over wires (+bit nq for const) or None."""
    nq = len(vecs)
    B = Basis()
    B.add(ones, 1 << nq)
    for q in range(nq):
        if q != w and vecs[q]:
            B.add(vecs[q], 1 << q)
    r, c = B.reduce(vecs[w])
    return None if r else c


def quad_member(vecs, w, ones, live):
    """vecs[w] in span of monomials (deg<=2) of live wires other than w. returns (cost, terms) or None.
    terms: list of monomials (tuples)."""
    others = [q for q in live if q != w]
    mons = [()] + [(q,) for q in others] + list(combinations(others, 2))
    B = Basis()
    for idx, m in enumerate(mons):
        if m == ():
            v = ones
        elif len(m) == 1:
            v = vecs[m[0]]
        else:
            v = vecs[m[0]] & vecs[m[1]]
        B.add(v, 1 << idx)
    r, c = B.reduce(vecs[w])
    if r:
        return None
    terms = [mons[i] for i in range(len(mons)) if (c >> i) & 1]
    return quad_cost(terms), terms


def quad_cost(terms):
    """Toffolis to compute the quadratic form: rank/2 of its alternating matrix."""
    qs = sorted({q for t in terms if len(t) == 2 for q in t})
    if not qs:
        return 0
    ix = {q: i for i, q in enumerate(qs)}
    n = len(qs)
    rows = [0] * n
    for t in terms:
        if len(t) == 2:
            a, b = ix[t[0]], ix[t[1]]
            rows[a] ^= 1 << b
            rows[b] ^= 1 << a
    # rank over GF(2)
    rank = 0
    rows = [r for r in rows]
    for col in range(n):
        pr = None
        for i in range(rank, n):
            if (rows[i] >> col) & 1:
                pr = i
                break
        if pr is None:
            continue
        rows[rank], rows[pr] = rows[pr], rows[rank]
        for i in range(n):
            if i != rank and (rows[i] >> col) & 1:
                rows[i] ^= rows[rank]
        rank += 1
    return rank // 2


def cold_intervals(ops, busy, nq):
    cnt = np.array([bin(int(v)).count('1') for v in busy])
    W = cnt.max()
    peak = cnt == W
    pk = np.concatenate([[0], np.cumsum(peak)])
    last = {}
    out = []
    for i, o in enumerate(ops):
        for q in set(o[1]):
            if q in last:
                a = last[q]
                if i - a > 1 and ((int(busy[a]) >> q) & 1):
                    npk = pk[i] - pk[a + 1]
                    if npk > 0:
                        pidx = np.nonzero(peak[a + 1:i])[0] + a + 1
                        out.append((int(npk), q, a, i, int(pidx[0]), int(pidx[-1])))
            last[q] = i
    out.sort(key=lambda t: -t[0])
    return out, cnt, W


def main():
    circ, busyp, snapp, outp = sys.argv[1:5]
    maxc = int(sys.argv[5]) if len(sys.argv) > 5 else 400
    h, ops = sim.parse(circ)
    nq = sim.nqubits(h, ops)
    busy = np.load(busyp)
    d = np.load(snapp)
    init, wid, val = d['init'], d['wid'], d['val']
    nbits = init.shape[1] * 8
    ns = len(d['xs']) * 3
    ones = (1 << ns) - 1
    ints, cnt, W = cold_intervals(ops, busy, nq)
    print('cold intervals covering peaks', len(ints), flush=True)
    ints = ints[:maxc]
    # test times: t1 in [a, p0-1], t2 in [p1+1, b-1]; up to 4 each, nearest to the peaks first
    need = {}
    for k, (npk, q, a, b, p0, p1) in enumerate(ints):
        t1s = sorted(set(np.linspace(a, p0 - 1, min(4, p0 - a)).astype(int))) if p0 > a else []
        t2s = sorted(set(np.linspace(p1 + 1, b - 1, min(4, b - 1 - p1)).astype(int))) if b - 1 > p1 else []
        for t in t1s:
            need.setdefault(t, []).append((k, 1))
        for t in t2s:
            need.setdefault(t, []).append((k, 2))
    res = [dict(npk=t[0], w=t[1], a=t[2], b=t[3], p0=t[4], p1=t[5], t1=[], t2=[]) for t in ints]
    n = 0
    for t, vecs in states_at(init, wid, val, list(need)):
        live = [q for q in range(nq) if vecs[q]]
        for k, side in need[t]:
            w = res[k]['w']
            c = affine_member(vecs, w, ones)
            if c is not None:
                r = (t, 0, 'aff', c)
            else:
                qm = quad_member(vecs, w, ones, live)
                r = (t, qm[0], 'quad', qm[1]) if qm else (t, None, 'none', None)
            res[k]['t%d' % side].append(r)
        n += 1
        if n % 50 == 0:
            print('times done', n, '/', len(need), flush=True)
    pickle.dump(res, open(outp, 'wb'))
    good = 0
    for r in res:
        ok1 = any(x[1] is not None for x in r['t1'])
        c2 = [x[1] for x in r['t2'] if x[1] is not None]
        if ok1 and c2:
            good += 1
            print('EVICT w%-2d a %5d b %5d peaks %5d [%d..%d] restore cost %d  t1 %s' % (
                r['w'], r['a'], r['b'], r['npk'], r['p0'], r['p1'], min(c2),
                [(x[0], x[2], x[1]) for x in r['t1']]))
    print('good', good, 'of', len(res))


if __name__ == '__main__':
    main()
