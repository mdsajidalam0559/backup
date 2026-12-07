import time, json, numpy as np
from isd2 import *
from gf import rank
z = np.load('col19_k14.npz'); out = {}
for name in ('c6_2', 'c9_2'):
    R, b, bank, dead = z[name + '_R'], z[name + '_b'], z[name + '_bank'], z[name + '_dead']
    R2, keep = reduce_cols(R); N = R2.shape[1]; vb = VB(N, 76)
    for h in range(76):
        m = bank == h; vb.add(h, R2[m], b[m])
    eng = Engine(vb, gpu=True); cpu = Engine(vb, gpu=False); rng = np.random.default_rng(5)
    for nb in (32, 256):
        t = time.time(); bases = []
        while len(bases) < nb:
            base, cand = eng.base(rng, np.ones(76, bool), np.ones(76))
            D0, r64, st, cn = eng.reduce(base, cand)
            if D0 > 0: bases.append((base, cand, D0, r64, st, cn))
        tb = time.time() - t
        need = min(15 - len(x[0]) - 2 for x in bases)
        t = time.time(); g, st, ntr = eng.run_bases(bases, max(1, need)); tg = time.time() - t
        ok = sum(1 for gg in g[:30] if rank(R2[np.isin(bank, gg)]) == rank(np.hstack([R2[np.isin(bank, gg)], b[np.isin(bank, gg)][:, None]])))
        r = dict(col=name, nbases=nb, base_sec=tb, trials=ntr, gpu_sec=tg, rate=ntr / tg, groups=len(g), valid_of_30=ok, stats=st.tolist())
        print(json.dumps(r), flush=True); out[f'{name}_{nb}'] = r
    t = time.time(); g, st, ntr = cpu.run_bases(bases[:8], max(1, need)); print('cpu trial rate', ntr / (time.time() - t), flush=True)
json.dump(out, open('/kaggle/working/bench2.json', 'w'))
