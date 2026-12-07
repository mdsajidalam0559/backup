import sys, numpy as np
sys.path.insert(0, 'an')
import kmsim
ops, regs = kmsim.parse(open('an/base.kmx').read())
xs = np.array([1,2,3,4,5,7,15,16,17,63,64,255,256,1000,4095,4096,65535,65536,100000,262143,262144,1048575,1048576,2000000,3133452,3000000,3145727 if False else 3133451], dtype=np.uint64)
stops = [int(a) for a in sys.argv[1:]]
sim = kmsim.Sim(ops, regs['x'], xs=xs)
pos = 0
for st in stops:
    sim.run(start=pos, stop=st); pos = st
    wires = [w for w in kmsim.quantum_wires(ops) if sim.get(w).any()]
    print('after op', st, 'nonzero wires', len(wires), ' '.join(wires))
    for j, x in enumerate(xs):
        bits = ''.join(str(int(sim.get(f'q{q}')[0] >> np.uint64(j) & np.uint64(1))) for q in range(46))
        print(f'{int(x):8d} {bits[:22]} {bits[22:26]} {bits[26:]}')
