"""Per-row cost of code T as a function of the low address bits l (the row-permutation gauge).

Rows of a group can be permuted freely (X = sum_b w_b u_b u_b^T), and code T depends on the address only via
l = address & 15, so each row can be placed where its helper pattern is cheapest.
"""
import numpy as np
import torch

import rlib
from rlib import NA, HELPER_MONO, mono


def all_h(model, th, w):
    return model.gn_diag(torch.tensor(th), torch.tensor(w), list(range(NA)))


def nearest_allowed_cost(x, tgt, h):
    """x (V,75) in LSB units; tgt helper (V,75); quadratic cost of the nearest T-allowed word."""
    base = np.floor(x).astype(np.int64)
    best = np.full(x.shape, np.inf)
    for o in range(-2, 4):
        c = (base + o) % 256
        ok = ((((c >> 7) ^ (c >> 6)) & 1) == tgt)
        d = ((c - x + 128) % 256) - 128
        best = np.where(ok, np.minimum(best, d * d), best)
    return 0.5 * h * best / 128.0 ** 2


def helper_for_l(l):
    return np.array([mono(HELPER_MONO[t % 5], np.array([l]))[0] for t in range(NA)])


def cost_by_l(ctx, U2, h):
    """(V,16) estimated T-rounding cost (error_2^2 units) of placing each row at low address l."""
    th0 = rlib.angles_from_vectors(U2, ctx.edges)
    out = np.zeros((len(U2), 16))
    for l in range(16):
        tgt = np.tile(helper_for_l(l), (len(U2), 1))
        th = rlib.gauge_fix(th0, ctx.tree, tgt)
        out[:, l] = nearest_allowed_cost(th * 128.0, tgt, h).sum(1)
    return out


def plain_cost(x, h):
    d = x - np.round(x)
    return (0.5 * h * (d / 128.0) ** 2).sum(1)
