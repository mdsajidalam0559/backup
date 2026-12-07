import numpy as np, sys, subprocess
from fail_ana import shot
import mkshots
meta, bt, s = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
k, pos, val = shot(meta, bt, s)
rng = np.random.default_rng(5)
pats = [(list(pos), list(val))]; desc = ['orig']
for i in range(k):
    for r in range(3):
        v = list(val); v[i] = int(rng.integers(1, 4096)); pats.append((list(pos), v)); desc.append(f'val{i}')
    for r in range(3):
        p = list(pos)
        while True:
            np_ = int(rng.integers(0, 4095))
            if np_ not in p: break
        p[i] = np_; pats.append((p, list(val))); desc.append(f'pos{i}')
    p = [x for j, x in enumerate(pos) if j != i]; v = [x for j, x in enumerate(val) if j != i]; pats.append((p, v)); desc.append(f'del{i}')
mkshots.write('runs/pert.bin', pats, seed=7)
r = subprocess.run(['sim/psim', '../v6/stage/dqi.kmb', 'runs/pert.bin', 'runs/pert.out', '1', '1'], capture_output=True, text=True)
fails = sorted({int(l.split()[4]) for l in r.stderr.splitlines() if l.startswith('FAIL')})
print('k', k, 'npat', len(pats), 'failing variants:', [(f, desc[f]) for f in fails if f < len(pats)][:80])

