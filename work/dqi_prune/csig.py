import sys, numpy as np, collections
import cmodel
from fail_ana import shot
rng = np.random.default_rng(11)
def sig(pos, val):
    r, _ = cmodel.run(pos, val); k = len(pos)
    return tuple((e[0][0], e[1] - k if e[1] is not None else None, (e[2] - k) if e[2] is not None else None) for e in r['events']), r
if __name__ == '__main__':
    for k in (30, 31, 32, 33, 34):
        C = collections.Counter()
        for t in range(60):
            pos = rng.choice(4095, k, replace=False); val = rng.integers(1, 4096, k)
            C[sig(pos, val)[0]] += 1
        print('k', k, 'random signatures (event kind, head-k, target-k):', C.most_common(4))
    for meta, lst in (('runs/big3.meta', ['79:542', '245:957', '305:747']), ('runs/fail5m.meta', open('runs/fail5m_list.txt').read().split())):
        for bs in lst:
            b, s_ = map(int, bs.split(':')); k, pos, val = shot(meta, b, s_)
            if k < 18: continue
            print('FAIL', bs, 'k', k, sig(pos, val)[0])
