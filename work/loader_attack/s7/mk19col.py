# build k14 v19 column systems (2 corrections each, tail 123 dropped, batch-14 dead cells in the column free)
import sys, pickle; sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/work/loader_attack/s7")
from colexport import *
V19 = '/home/sajid/Work/google_quantum_ai/work/v19/stage/dfthcsos/submission.npz'
Z = load_npz(V19); dead = dead_mask(Z); L = pickle.load(open('/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/gp19_desc.pkl', 'rb'))
E = extract(L[14], words(V19), 14)
specs = {'c6_2': (6, [(120, 'u'), (122, 'u')], {123}), 'c9_2': (9, [(121, 'u'), (122, 'v')], {123}),
         'c6_3': (6, [(120, 'u'), (122, 'u'), (123, 'u')], set()), 'c9_3': (9, [(121, 'u'), (122, 'v'), (123, 'v')], set())}
out = {}
for name, (rho, corr, drop) in specs.items():
    dc = deadcells_for(dead, 14, rho)
    cs, R, b, bank, ns = build(E, rho, corr, drop, dc)
    out[name + '_R'] = R; out[name + '_b'] = b; out[name + '_bank'] = bank; out[name + '_ns'] = ns; out[name + '_rank'] = rank(R)
    out[name + '_dead'] = np.array([len(dc.get(h, [])) for h in range(76)])
    print(name, R.shape, 'rank', out[name + '_rank'], 'dead banks', (out[name + '_dead'] > 0).sum())
np.savez_compressed('/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/solver/col19_k14.npz', **out)
