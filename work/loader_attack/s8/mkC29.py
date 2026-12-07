# block targets (reduced coords) from goodpjw v29 loaders -> s7/solver/C29_k{k}.npz  (+ low-rank report of their Z)
import sys, numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s8'); sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7')
from blk29 import S29, auto_groups
import zan4, mkC
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/solver')
from gf import solve, rank
zan4.solve = solve; mkC.solve = solve
from dec8 import groups_decomp
for k in map(int, sys.argv[1:]):
    S = S29(k); groups = auto_groups(S); Psi = groups_decomp(S, groups); out = {}
    for b in range(3):
        C, R = mkC.block_C(S, groups, Psi, b)
        out[f'C{b+1}'] = C; out[f'o{b+1}'] = R['o']; out[f'l{b+1}'] = R['l']; out[f'V{b+1}'] = R['V']
        print(k, 'block', b + 1, 'C', C.shape, 'rank', rank(C), 'o,l', R['o'], R['l'], 'dimV', len(R['V']), 'C in V', rank(np.vstack([R['V'], C])) == len(R['V']))
        if b == 0: zan4.lowrank_report(R, top=4)
    np.savez_compressed(f'/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/solver/C29_k{k}.npz', **out)
