"""Instrumented copy of the kit model's extract (same math), recording 24-bit intermediates per op."""
import sys, numpy as np, collections
import cmodel
from cmodel import M, f
from fail_ana import shot
def extract_trace(bank, h=35):
    bank = list(bank); tr = []
    for idx, op in enumerate(M.plan(h)):
        if op['kind'] == 'coordinates':
            bank[2 * op['head']] ^= f.mul(op['c'], bank[2 * op['head'] + 1]); continue
        if op['kind'] == 'local':
            i = 2 * op['head']; j = i + 2
            u = M.get(bank, j) ^ bank[i + 1]
            tr.append(('L', idx, op['head'], u, None))
            a, b = M.coords(f.einv(u), op['c']); bank[j:j + 2] = [a, b]; continue
        i = 2 * op['head']; j = op['target']; a, b = bank[i:i + 2]; u = M.get(bank, j); v = M.get(bank, j + 2); q = op['q']
        u ^= M.ehead(a, b, op['c']); v ^= b
        tr.append(('J', idx, op['head'], u, v))
        u, v = M.J(u, v); v = u ^ f.escale(v, q); u = f.escale(u, q)
        M.put(bank, j, u); M.put(bank, j + 2, v)
    return bank, tr
def feats(pos, val):
    k = len(pos); c = cmodel.case_from(pos, val); jet = M.initial(c['syndrome'])
    bank, tr = extract_trace(jet)
    F = collections.Counter()
    for kind, idx, head, u, v in tr:
        rel = head - k
        if rel >= 0: continue  # post-termination ops are structural
        if u == 0: F[(kind, 'u0')] += 1
        if (u >> 12) == 0: F[(kind, 'u_sub')] += 1
        if (u & 4095) == 0: F[(kind, 'u_lo0')] += 1
        if v is not None:
            if v == 0: F[(kind, 'v0')] += 1
            if (v >> 12) == 0: F[(kind, 'v_sub')] += 1
            if (v & 4095) == 0: F[(kind, 'v_lo0')] += 1
            if u == v: F[(kind, 'u=v')] += 1
    return F
if __name__ == '__main__':
    fails = []
    for meta, lst in (('runs/big3.meta', ['79:542', '245:957', '305:747']), ('runs/fail5m.meta', open('runs/fail5m_list.txt').read().split())):
        for bs in lst:
            b, s_ = map(int, bs.split(':')); k, pos, val = shot(meta, b, s_)
            if k >= 18: fails.append((bs, pos, val))
    FA = collections.Counter(); per = []
    for bs, pos, val in fails:
        F = feats(pos, val); FA.update({key: 1 for key in F}); per.append((bs, dict(F)))
    rng = np.random.default_rng(4); FR = collections.Counter(); n = 200
    for t in range(n):
        k = int(rng.choice([29, 30, 31, 32, 33, 34])); pos = rng.choice(4095, k, replace=False); val = rng.integers(1, 4096, k)
        FR.update({key: 1 for key in feats(pos, val)})
    print('fails', len(fails), 'shots with feature:', dict(FA)); print('random', n, dict(FR))
    for bs, F in per[:40]: print(bs, F)
