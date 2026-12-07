import sys, numpy as np, sim
path, busyf = sys.argv[1], sys.argv[2]
h, ops = sim.parse(path)
busy = np.load(busyf)
cnt = np.array([bin(int(v)).count('1') for v in busy])
tof = np.array([1 if op[0] in ('CCX','CCZ','CSWAP') else 0 for op in ops])
rot = [i for i,op in enumerate(ops) if op[0]=='Z_POW']
print('ops', len(ops), 'static tof', tof.sum(), 'Z_POW at', rot[:3], '...', rot[-3:], 'n', len(rot))
step = int(sys.argv[3]) if len(sys.argv)>3 else 1000
for a in range(0, len(ops), step):
    b = min(len(ops), a+step)
    print(f'{a:6d}-{b:6d} tof {tof[a:b].sum():4d} cum {tof[:b].sum():5d} maxw {cnt[a:b].max():2d} minw {cnt[a:b].min():2d} ops@max {(cnt[a:b]==cnt.max()).sum():4d}')
