# Copyright 2026 Syed Asad Ali. Apache-2.0. Credits: Opus and Astra.
# Modified 2026: new driver (not part of the original source).  Runs the lineage's rank-74
# low-basis planner (scripts/compile_basis.py, unchanged) on an arbitrary 1,220-row table from
# this tree's compiler/verification folders, e.g. marculera v6's words, for A/B against
# the public loaders.  usage: basis_marc.py <npz> <outdir> <k> <seeds e.g. 7,8,9> [generic]
import os, sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for d in ('compiler', 'scripts', 'verification'):
    sys.path.insert(0, str(ROOT / d))
import compile_basis as cb
import random, time
from planner import BlockPlan, descend_smart, local_search, physical_cuts, solve_padding, NDIM
from minrank import slices, find_basis, find_basis_generic
from lowbasis import inverse15, transform_target


def even_fix(bp, R, rng, tries=400):
    """Descent ended at odd dimension with rank d-1: drop one more cut so d is even and the
    pairing is perfect (the lineage's plan_one discarded such seeds)."""
    for _ in range(tries):
        i = rng.randrange(5)
        if not R[i]:
            continue
        y = rng.getrandbits(len(R[i])) or 1
        p = (y & -y).bit_length() - 1
        Rn = [list(x) for x in R]
        Rn[i] = [R[i][j] ^ (R[i][p] if (y >> j) & 1 else 0) for j in range(len(R[i])) if j != p]
        cuts = [list(bp.F[b]) + list(Rn[b]) for b in range(5)]
        d, sp, r = bp.check(cuts, rng)
        if d % 2 == 0 and sp == d and r == d:
            return cuts
    return None


def plan_one(target, seeds=(7,), trials=40, verbose=True, time_limit=None, generic=False):
    T = slices(target); best = None; t0 = time.time()
    for seed in seeds:
        rng = random.Random(seed); rows = None
        for att in range(6):
            rows = find_basis_generic(T, rng, verbose=False, time_limit=120) if (generic or att >= 3) else find_basis(T, rng, max_xy=6000)
            if rows is not None:
                break
        if rows is None:
            print(f'   seed {seed}: no rank-74 basis found ({time.time()-t0:.0f}s)', flush=True); continue
        B = inverse15(rows); tt = transform_target(target, B)
        bp = BlockPlan(tt, cb.PARTS5, [], per_coord=True, hmax=76)
        path = descend_smart(bp, seed=seed, per_block=cb.PER_BLOCK, time_limit=900)
        perfect = [c for c, (R, d, r) in path.items() if r == d and d % 2 == 0]
        cuts = None
        if perfect:
            R, d, r = path[max(perfect)]; cuts = [list(bp.F[i]) + list(R[i]) for i in range(5)]
        last = min(path); R, d, r = path[last]
        if d % 2 and r == d - 1:
            fixed = even_fix(bp, R, rng)
            if fixed is not None and (cuts is None or sum(map(len, fixed)) > sum(map(len, cuts))):
                cuts = fixed
        if cuts is None:
            print(f'   seed {seed}: full {[len(f) for f in bp.full]} no perfect pairing (last sum c {last}, d {d}, rank {r}) ({time.time()-t0:.0f}s)', flush=True); continue
        c0 = sum(map(len, cuts))
        bp.best = cuts
        cuts = local_search(bp, cuts, seconds=cb.LS_SECONDS, seed=seed + 3, verbose=False)
        c = sum(map(len, cuts)); d = NDIM - c
        F = solve_padding(physical_cuts(cb.PARTS5, cuts, Binv=rows), target[76])
        print(f'   seed {seed}: full {[len(f) for f in bp.full]} start {c0} -> LS {c} cuts -> products {d // 2}; padding {"ok" if F is not None else "UNSOLVABLE"} ({time.time()-t0:.0f}s)', flush=True)
        if F is None:
            continue
        if best is None or c > best['sum_c']:
            best = {'sum_c': c, 'rows': rows, 'B': B, 'cuts': cuts, 'F': F, 'd': d}
    return best


cb.plan_one = plan_one

if __name__ == '__main__':
    W = np.load(sys.argv[1])['angle_words']
    assert len(W) == 1220, 'compile_basis is hard-wired to the 1,220-row layout (hmax=76, padding at 1220)'
    out = Path(sys.argv[2]); k = int(sys.argv[3])
    seeds = tuple(int(x) for x in sys.argv[4].split(','))
    cb.STOP_AT = 10 ** 9       # do not stop at 190 products: keep trying every seed
    r = cb.compile_one(W, k, out, seeds=seeds, generic=len(sys.argv) > 5 and sys.argv[5] == 'generic')
    print('RESULT', json.dumps(r), flush=True)
    (out / f'angle_k_{k}.result.json').write_text(json.dumps(r, indent=1) + '\n')
