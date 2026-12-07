# Copyright 2026 Syed Asad Ali. Apache-2.0. Credits: Opus and Astra.
# Modified 2026 for parameterized address layouts (see compiler/layout.py).
# New file (2026): alternative starting points for the block-cut local search, for A/B tests
# against planner.top_down (whose fast start uses random hyperplane drops).
"""Scored top-down and bottom-up starts for planner.local_search."""
import random, time
from planner import descend_smart, NDIM


def top_down_scored(bp, seed=3, time_limit=900, verbose=False, per_block=6):
    """Rank-guided descent from saturation with scored drops (planner.descend_smart); returns
    the perfect-pairing state with the most cuts on the path, or None."""
    path = descend_smart(bp, seed=seed, per_block=per_block, time_limit=time_limit, verbose=verbose)
    perfect = [c for c, (R, d, r) in path.items() if r == d and d % 2 == 0]
    if not perfect:
        return None
    R, d, r = path[max(perfect)]
    return [list(bp.F[i]) + list(R[i]) for i in range(len(R))]


def bottom_up(bp, seed=3, time_limit=900, verbose=False):
    """Greedy from the forced cuts upwards (planner.BlockPlan.greedy)."""
    return bp.greedy(seed=seed, time_limit=time_limit, verbose=verbose, extra_random=200)
