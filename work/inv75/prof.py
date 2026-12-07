import numpy as np, sys
from sim75 import *
h, ops = parse('base.kmx')
xs = sample_x(1<<14)
s = Sim(xs, 37, 'rand', 3).run(ops, count=True)
f = s.fires / s.N
tofi = [i for i,o in enumerate(ops) if o[0] in TOF]
np.save('fires_base.npy', s.fires)
# region profile per 1000 ops
for b in range(0, len(ops), 1000):
    ii = [i for i in tofi if b <= i < b+1000]
    st = sum(1 for i in ii); ex = sum(f[i] for i in ii)
    full = sum(1 for i in ii if f[i] > 0.999); half = sum(1 for i in ii if 0.3 < f[i] < 0.7); zero = sum(1 for i in ii if f[i] < 1e-9)
    print(f'{b:6d} static {st:4d} exec {ex:7.2f} always {full:4d} ~half {half:4d} never {zero:3d}')
print('total exec', sum(f[i] for i in tofi), 'static', len(tofi))
neverops = [i for i,o in enumerate(ops) if s.fires[i]==0 and o[0] not in ('PUSH_CONDITION','POP_CONDITION')]
print('ops never executed on sample:', len(neverops), 'of which toffoli', sum(1 for i in neverops if ops[i][0] in TOF))
