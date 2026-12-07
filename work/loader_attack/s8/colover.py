# overdetermination of 2-correction special-column systems (rows - 5*rank) under various free-cell assumptions
import sys, pickle, numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7'); sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/solver')
from colexport import *
V22 = '/home/sajid/Work/google_quantum_ai/work/v22/stage/dfthcsos/submission.npz'
Z = load_npz(V22); dead = dead_mask(Z); W = words(V22)
L = pickle.load(open('/home/sajid/Work/google_quantum_ai/work/loader_attack/s8/gp29_desc.pkl', 'rb'))
def cells(batches, rho):
    d = {}
    for h in range(76):
        a = 16 * h + rho; js = sorted(set(j for k in batches for j in range(5) if dead[a, 5 * k + j]))
        if js: d[h] = js
    return d
def over(k, rho, corr, drop, batches):
    E = extract(L[k], W, k); dc = cells(batches, rho)
    cs, R, b, bank, ns = build(E, rho, corr, drop, dc)
    r = rank(R); per = np.bincount(bank, minlength=76)
    print(f'k{k} col {rho} corr {corr} drop {drop} free batches {batches}: free banks {len(dc)}, rows {len(R)}, rank {r}, over(rows-5rank) {len(R) - 5 * r}, eq/bank min/median/max {per.min()}/{int(np.median(per))}/{per.max()}', flush=True)
if __name__ == '__main__':
    over(14, 6, [(120, 'u'), (122, 'u')], set(), [14]); over(14, 9, [(121, 'u'), (122, 'v')], set(), [14])
    over(4, 3, [(126, 'u'), (129, 'u')], set(), [4])
    for bt in ([9], [9, 10]): over(10, 7, [(126, 'u'), (128, 'u')], {129}, bt)
    for bt in ([], [10]): over(10, 6, [(127, 'u'), (128, 'v')], {129}, bt)
    over(10, 7, [(126, 'u'), (128, 'u'), (129, 'u')], set(), [])
