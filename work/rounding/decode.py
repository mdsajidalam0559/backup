"""Min-cost code-aware word selection for one batch (5 columns) of a dfthcsos angle table.

Given continuous theta/pi (gauge-fixed into the half circle of code T) and a per-angle quadratic cost
h * (word/128 - theta)^2, choose words such that
  T  (every column): bit7 ^ bit6 == helper monomial of the low address bits  (candidate filter)
  C1 (coded batch) : bit 0 of each word affine per 16-row block             (exact per-block decode, 32 codewords)
  C2/C3 (coded)    : XOR bit 1 affine and XOR bit 2 quadratic per block    (exact joint per-block decode over
                     32 x 2048 codeword pairs, with an exact per-row DP over the 5 words for the parity costs)
C1 is decoded first (each column separately, with costs minimised over the other bits), then C2/C3 jointly.
Rows with active=False are don't-care (cost 0, not assigned). Rows with a fixed word keep it (other values cost BIG).
"""
from __future__ import annotations

import numpy as np

from rlib import AFF, QUAD, helper_target

BIG = 1e30
K = 10                      # candidates per angle: floor-4 .. floor+5


def candidates(theta, h, rows_target_helper, fixed_words=None):
    """theta, h: (A,5) ; returns cand (A,5,K) int words and cost (A,5,K)."""
    # project angles that drifted out of their code-T half circle back onto its nearest edge
    lo = np.where(rows_target_helper == 0, -0.5, 0.5)
    rel = np.mod(theta - lo, 2.0)                      # position inside [lo, lo+2)
    out = rel >= 1.0
    edge = np.where(rel - 1.0 < 0.5, lo + 1.0 - 0.5 / 128, lo)   # nearer edge: top (exclusive) or bottom
    theta = np.where(out, np.mod(edge, 2.0), theta)
    base = np.floor(theta * 128.0).astype(np.int64)
    off = np.arange(-4, K - 4)
    cand = (base[:, :, None] + off[None, None, :]) % 256
    diff = (cand / 128.0 - theta[:, :, None] + 1.0) % 2.0 - 1.0
    cost = 0.5 * h[:, :, None] * diff ** 2
    ok = ((((cand >> 7) ^ (cand >> 6)) & 1) == rows_target_helper[:, :, None])
    cost = np.where(ok, cost, BIG)
    if fixed_words is not None:
        fw, fm = fixed_words            # (A,5) words, (A,5) bool fixed
        same = cand == fw[:, :, None]
        anysame = same.any(2)
        # make sure the fixed word is a candidate: put it in slot 0 if not present
        need = fm & ~anysame
        cand[need, 0] = fw[need]
        same = cand == fw[:, :, None]
        cost = np.where(fm[:, :, None], np.where(same, 0.0, BIG), cost)
    return cand, cost


def _block_affine_decode(c0, c1, A):
    """c0, c1: (A,) costs of bit value 0 / 1. Returns the chosen bit (A,) from the best affine codeword per block."""
    nb = -(-A // 16)
    C0 = np.zeros(nb * 16); C1 = np.zeros(nb * 16)
    C0[:A] = c0; C1[:A] = c1
    C0 = C0.reshape(nb, 16); C1 = C1.reshape(nb, 16)
    tot = C0 @ (1 - AFF).T + C1 @ AFF.T              # (nb, 32)
    a = tot.argmin(1)
    return AFF[a].reshape(-1)[:A]


def decode_batch(theta, h, active, helper, coded, fixed=None):
    """Returns words (A,5) (garbage on inactive rows) for one batch."""
    A = theta.shape[0]
    cand, cost = candidates(theta, h, helper, fixed)
    cost = np.where(active[:, None, None], cost, 0.0)
    if not coded:
        k = cost.argmin(2)
        return np.take_along_axis(cand, k[:, :, None], 2)[:, :, 0]
    # C1: per column, bit 0 affine per block.
    b0 = cand & 1
    for j in range(5):
        c0 = np.where(b0[:, j] == 0, cost[:, j], BIG).min(1)
        c1 = np.where(b0[:, j] == 1, cost[:, j], BIG).min(1)
        bit = _block_affine_decode(np.minimum(c0, BIG), np.minimum(c1, BIG), A)
        cost[:, j] = np.where(b0[:, j] == bit[:, None], cost[:, j], np.where(active[:, None], BIG, 0.0))
    # C2/C3: per-row DP over the 5 words, states s = p1 + 2 p2.
    st = ((cand >> 1) & 1) + 2 * ((cand >> 2) & 1)     # (A,5,K)
    dp = np.full((A, 4), BIG); dp[:, 0] = 0.0
    choice = np.zeros((A, 5, 4), dtype=np.int64)        # chosen candidate index for word j given state after j
    prev = np.zeros((A, 5, 4), dtype=np.int64)
    for j in range(5):
        new = np.full((A, 4), BIG); ch = np.zeros((A, 4), dtype=np.int64); pv = np.zeros((A, 4), dtype=np.int64)
        for k in range(cand.shape[2]):
            for s in range(4):
                s2 = s ^ st[:, j, k]
                v = dp[:, s] + cost[:, j, k]
                better = v < new[np.arange(A), s2]
                idx = np.nonzero(better)[0]
                new[idx, s2[idx]] = v[idx]; ch[idx, s2[idx]] = k; pv[idx, s2[idx]] = s
        dp = np.minimum(new, BIG); choice[:, j] = ch; prev[:, j] = pv
    dp = np.where(active[:, None], dp, 0.0)
    nb = -(-A // 16)
    D = np.zeros((nb * 16, 4)); D[:A] = dp; D = D.reshape(nb, 16, 4)
    best_s = np.zeros((nb, 16), dtype=np.int64)
    for hb in range(nb):
        c = D[hb]                                          # (16,4)
        p1 = AFF                                           # (32,16)
        c0 = np.take_along_axis(np.broadcast_to(c, (32, 16, 4)), (p1 + 0)[:, :, None], 2)[:, :, 0]   # p2 = 0
        c1 = np.take_along_axis(np.broadcast_to(c, (32, 16, 4)), (p1 + 2)[:, :, None], 2)[:, :, 0]   # p2 = 1
        tot = c0.sum(1)[:, None] + (c1 - c0) @ QUAD.T                                                  # (32,2048)
        a, q = np.unravel_index(np.argmin(tot), tot.shape)
        best_s[hb] = AFF[a] + 2 * QUAD[q]
    s = best_s.reshape(-1)[:A]
    words = np.zeros((A, 5), dtype=np.int64)
    rows = np.arange(A)
    for j in range(4, -1, -1):
        k = choice[rows, j, s]
        words[:, j] = cand[rows, j, k]
        s = prev[rows, j, s]
    return words
