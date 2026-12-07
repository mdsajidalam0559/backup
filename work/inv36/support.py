#!/usr/bin/env python3
"""support.py -- for eviction candidates (from span.py pickle), find a small support S such that the evicted wire's
value is a function of S at t1 and at t2 (sampled lanes), and the ANF of that function.
usage: support.py CIRC.kmx BUSY.npy SNAP.npz SPAN.pkl OUT.pkl
"""
import pickle
import sys

import numpy as np

import sim
import span


def is_func(M, w, S):
    if not S:
        return M[w].min() == M[w].max()
    key = np.zeros(M.shape[1], np.int64)
    for i, q in enumerate(S):
        key |= M[q].astype(np.int64) << i
    k2 = key | (M[w].astype(np.int64) << len(S))
    return len(np.unique(key)) == len(np.unique(k2))


def min_support(M, w, live, orders=3, rng=np.random.default_rng(1)):
    best = None
    base = [q for q in live if q != w]
    if not is_func(M, w, base):
        return None
    for o in range(orders):
        S = list(base)
        order = list(S)
        rng.shuffle(order)
        for q in order:
            T = [p for p in S if p != q]
            if is_func(M, w, T):
                S = T
        if best is None or len(S) < len(best):
            best = S
    return sorted(best)


def anf(M, w, S):
    """ANF monomials (as tuples of wires) of w as a function of S (sampled; unseen points treated as don't-care=0)."""
    n = len(S)
    tt = np.zeros(1 << n, np.int8)
    key = np.zeros(M.shape[1], np.int64)
    for i, q in enumerate(S):
        key |= M[q].astype(np.int64) << i
    tt[key] = M[w]
    seen = np.zeros(1 << n, bool)
    seen[key] = True
    a = tt.copy()
    for i in range(n):
        step = 1 << i
        for j in range(1 << n):
            if j & step:
                a[j] ^= a[j ^ step]
    mons = [tuple(S[i] for i in range(n) if (j >> i) & 1) for j in range(1 << n) if a[j]]
    return mons, int(seen.sum()), 1 << n


def main():
    circ, busyp, snapp, spanp, outp = sys.argv[1:6]
    h, ops = sim.parse(circ)
    nq = sim.nqubits(h, ops)
    d = np.load(snapp)
    init, wid, val = d['init'], d['wid'], d['val']
    nl = len(d['xs']) * 3
    res = pickle.load(open(spanp, 'rb'))
    need = {}
    for k, r in enumerate(res):
        for side in (1, 2):
            for x in r['t%d' % side]:
                need.setdefault(x[0], []).append((k, side))
    out = [dict(r, s1=[], s2=[]) for r in res]
    for t, vecs in span.states_at(init, wid, val, list(need)):
        M = np.stack([np.array([(v >> i) & 1 for i in range(nl)], np.int8) if v else np.zeros(nl, np.int8)
                      for v in vecs]) if False else None
        # faster unpack
        M = np.zeros((nq, nl), np.int8)
        for q, v in enumerate(vecs):
            if v:
                b = np.frombuffer(v.to_bytes((nl + 7) // 8, 'little'), np.uint8)
                M[q] = np.unpackbits(b, bitorder='little')[:nl]
        live = [q for q in range(nq) if M[q].any()]
        for k, side in need[t]:
            w = out[k]['w']
            S = min_support(M, w, live)
            if S is None:
                out[k]['s%d' % side].append((t, None, None))
                continue
            if len(S) <= 14:
                mons, seen, tot = anf(M, w, S)
            else:
                mons, seen, tot = None, 0, 0
            out[k]['s%d' % side].append((t, S, mons))
    pickle.dump(out, open(outp, 'wb'))
    for r in out:
        def best(lst):
            c = [(len(x[1]), x) for x in lst if x[1] is not None]
            return min(c, key=lambda z: z[0])[1] if c else None
        b1, b2 = best(r['s1']), best(r['s2'])
        f = lambda b: 'none' if b is None else 'S%d deg%s nmon%s' % (
            len(b[1]), max((len(m) for m in b[2]), default=0) if b[2] is not None else '?',
            len(b[2]) if b[2] is not None else '?')
        print('w%-2d a %5d b %5d peaks %5d  t1: %-22s t2: %s' % (r['w'], r['a'], r['b'], r['npk'], f(b1), f(b2)))


if __name__ == '__main__':
    main()
