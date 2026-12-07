"""Collect classical intermediate quantities of the kit model pipeline; test which ones are zero in failing shots."""
import sys, numpy as np, collections
import cmodel
from cmodel import M, f
from cconv import frob
from fail_ana import shot
def quantities(pos, val, h=35):
    k = len(pos); c = cmodel.case_from(pos, val, h); s = c['syndrome']; Q = {}
    jet = M.initial(s, h)
    for i, v in enumerate(jet): Q[('jet', i)] = v
    heads = M.extract(jet, h)
    for i, v in enumerate(heads): Q[('head', i - 2 * k)] = v
    A, B, tail = M.cf_audit.synth(f, M.constants(h)[1], [heads[i:i + 2] for i in range(0, len(heads), 2)])
    for i, v in enumerate(tail): Q[('tail', i)] = v
    for i, v in enumerate(A): Q[('A', i)] = v
    for i, v in enumerate(B): Q[('B', i)] = v
    Bf = frob((B + [0] * 36)[:35], 2048); Af = frob((A + [0] * 35)[:35], 2048)
    E = Bf[::2]; O = Bf[1::2]
    E = [e ^ f.mul(E[-1], o) for e, o in zip(E[:17], O)] + [E[17]]
    F = O + [1]; G = E[:-1]; lvl = 0
    while len(F) > 2:
        a = G[-1]; Q[('lead', lvl)] = a; ai = f.inv(a) if a else 1
        q1 = f.mul(F[-1], ai); T = F[:]
        for i in range(len(G)): T[i + 1] ^= f.mul(q1, G[i])
        q0 = f.mul(T[-2], ai)
        for i in range(len(G)): T[i] ^= f.mul(q0, G[i])
        Q[('q1', lvl)] = q1; Q[('q0', lvl)] = q0
        F, G = G, T[:-2]; lvl += 1
    for i, v in enumerate(G): Q[('glast', i)] = v
    for i, v in enumerate(F): Q[('flast', i)] = v
    return Q
if __name__ == '__main__':
    fails = []
    for meta, lst in (('runs/big3.meta', ['79:542', '245:957', '305:747']), ('runs/fail5m.meta', open('runs/fail5m_list.txt').read().split())):
        for bs in lst:
            b, s_ = map(int, bs.split(':')); k, pos, val = shot(meta, b, s_)
            if k >= 18: fails.append((bs, pos, val))
    Z = collections.Counter(); ONE = collections.Counter(); seen = collections.Counter()
    for bs, pos, val in fails:
        Q = quantities(pos, val)
        for key, v in Q.items():
            seen[key] += 1
            if v == 0: Z[key] += 1
            if v == 1: ONE[key] += 1
    # random controls
    rng = np.random.default_rng(3); Zr = collections.Counter(); seenr = collections.Counter()
    for t in range(150):
        k = int(rng.choice([29, 30, 31, 32, 33, 34])); pos = rng.choice(4095, k, replace=False); val = rng.integers(1, 4096, k)
        for key, v in quantities(pos, val).items():
            seenr[key] += 1
            if v == 0: Zr[key] += 1
    print('n fails', len(fails))
    rows = []
    for key in seen:
        if seen[key] >= 5:
            rows.append((Z[key] / seen[key] - Zr.get(key, 0) / max(seenr.get(key, 1), 1), key, Z[key], seen[key], Zr.get(key, 0), seenr.get(key, 0), ONE[key]))
    rows.sort(reverse=True)
    for r in rows[:25]: print(r)
