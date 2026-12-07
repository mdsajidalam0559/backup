"""Standard Euclid (x^70, S) with all quotient/remainder/cofactor data: look for 12-bit zeros and 24-bit (pair) zeros."""
import sys, numpy as np, collections
from fail_ana import shot, analyze, mul, inv
from fail_ana2 import deg, pdivmod
def padd(a, b):
    n = max(len(a), len(b)); return [(a[i] if i < len(a) else 0) ^ (b[i] if i < len(b) else 0) for i in range(n)]
def pmul(a, b):
    r = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b): r[i + j] ^= mul(x, y)
    return r
def feats(syn, k):
    r0 = [0] * 70 + [1]; r1 = syn[:] + [0]; s0, s1 = [0], [1]; F = collections.Counter(); step = 0
    while deg(r1) >= 35:
        q, r = pdivmod(r0, r1)
        d = deg(r1)
        # 12-bit: quotient coefficients, remainder top coeffs, cofactor top coeffs
        for nm, poly in (('q', q[:deg(q) + 1]), ('r', r1[max(0, d - 3):d + 1]), ('s', s1[max(0, deg(s1) - 2):deg(s1) + 1])):
            for i, c in enumerate(poly):
                if c == 0: F[(nm + '0', step - k)] += 1
            for i in range(len(poly) - 1):
                if poly[i] == 0 and poly[i + 1] == 0: F[(nm + '00', step - k)] += 1
        snew = padd(s0, pmul(q, s1)); s0, s1 = s1, snew; r0, r1 = r1, r; step += 1
    Om = r1[:deg(r1) + 1]; lam = s1[:deg(s1) + 1]
    for i, c in enumerate(Om):
        if c == 0: F[('Om0', i - len(Om))] += 1
    for i, c in enumerate(lam):
        if c == 0: F[('lam0', i)] += 1
    F[('steps-k', step - k)] += 1
    return F
if __name__ == '__main__':
    fails = []
    for meta, lst in (('runs/big3.meta', ['79:542', '245:957', '305:747']), ('runs/fail5m.meta', open('runs/fail5m_list.txt').read().split())):
        for bs in lst:
            b, s_ = map(int, bs.split(':')); k, pos, val = shot(meta, b, s_)
            if k >= 18: fails.append((bs, k, analyze(k, pos, val)['syn']))
    FA = collections.Counter()
    for bs, k, syn in fails:
        F = feats(syn, k); FA.update({key: 1 for key in F if not key[0].startswith('steps')})
    rng = np.random.default_rng(8); FR = collections.Counter(); n = 300
    for t in range(n):
        k = int(rng.choice([29, 30, 31, 32, 33, 34])); pos = rng.choice(4095, k, replace=False); val = rng.integers(1, 4096, k)
        FR.update({key: 1 for key in feats(analyze(k, pos, val)['syn'], k) if not key[0].startswith('steps')})
    print('fails', len(fails))
    print('FAIL features:', sorted(FA.items(), key=lambda x: -x[1])[:20])
    print('RANDOM features (of %d):' % n, sorted(FR.items(), key=lambda x: -x[1])[:20])
