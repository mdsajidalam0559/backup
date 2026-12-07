import time, json, numpy as np
from isdk import *
z = np.load('col19_k14.npz'); res = {}
name = 'c6_2'; R, b, bank = z[name + '_R'], z[name + '_b'], z[name + '_bank']
R2, keep = reduce_cols(R); N = R2.shape[1]
vb = VB(N, 76)
for h in range(76):
    m = bank == h; vb.add(h, R2[m], b[m])
A = vb.arrays()
try:
    g = GPU(); print('gpu ok', flush=True)
except Exception as e:
    print('GPU init failed', repr(e), flush=True); raise
for block in (64, 128, 256):
    for nt in (8192, 65536):
        t = time.time(); gr, st = g.run(A, N, np.ones(76), np.ones(76), 15, N - 18, nt, tid0=0, seed=7, block=block)
        dt = time.time() - t
        ok = 0
        for gg in list(set(gr))[:20]:
            m = np.isin(bank, [vb.v[i][0] for i in gg]); ok += rank(R2[m]) == rank(np.hstack([R2[m], b[m][:, None]]))
        r = dict(block=block, nt=nt, sec=dt, rate=nt / dt, groups=len(set(gr)), valid_of_20=int(ok), stats=st.tolist())
        print(json.dumps(r), flush=True); res[f'{block}_{nt}'] = r
cpu = CPU() if os.system('which gcc > /dev/null') == 0 else None
if cpu:
    t = time.time(); gr, st = cpu.run(A, N, np.ones(76), np.ones(76), 15, N - 18, 2000, seed=7); print('cpu rate', 2000 / (time.time() - t), flush=True)
json.dump(res, open('/kaggle/working/bench.json', 'w'))
