"""Export per-bank equation rows for one special column (k14 plan A).  rows over x = [shifts (ns) | kappa (25)] + rhs."""
import sys; sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/work/loader_attack/s7")
from colsys import *
def deadcells_for(dead, k, rho):
    d = {}
    for h in range(76):
        a = 16 * h + rho; js = [j for j in range(5) if dead[a, 5 * k + j]]
        if js: d[h] = js
    return d
def build(E, rho, corr, drop, dead_cells, use_dead=True):
    cs = ColSys(E, rho, corr, dead_cells=dead_cells if use_dead else {})
    keep = [i for i, (n, s) in enumerate(cs.sh) if n not in drop]
    cs.sh = [cs.sh[i] for i in keep]; cs.cols = [cs.cols[i] for i in keep]
    ns = len(cs.sh); rows = []; rhs = []; bank = []
    for h in range(76):
        As, F, r = cs.bank_rows(h)
        R = np.hstack([As, F.astype(np.uint8)])
        rows.append(R); rhs.append(r); bank += [h] * len(R)
    return cs, np.vstack(rows).astype(np.uint8), np.concatenate(rhs).astype(np.uint8), np.array(bank), ns
