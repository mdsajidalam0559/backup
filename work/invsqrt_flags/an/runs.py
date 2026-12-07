import numpy as np, sys
d = np.load(sys.argv[1]); hist = d['hist']; tof = d['tof']; lines = d['lines']
c = hist.sum(1)
W = int(sys.argv[2]) if len(sys.argv) > 2 else c.max()
runs = []; s = None
for i, v in enumerate(c):
    if v >= W and s is None: s = i
    if v < W and s is not None: runs.append((s, i - 1)); s = None
if s is not None: runs.append((s, len(c) - 1))
print(len(runs), 'runs at width >=', W)
for s, e in runs:
    print(f'ops {s:6d}..{e:6d} len {e-s+1:5d} tof {tof[s]:5d}..{tof[e]:5d}')
# coarse profile
for i in range(0, len(c), 400):
    print(i, tof[i], c[i:i+400].min(), c[i:i+400].max())
