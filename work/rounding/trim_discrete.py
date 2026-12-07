"""Discrete-domain trim of a coded public table: (8,143,44) words -> (8,B',44) words, codes kept.

  1. delete d = 143 - B' rows per group, greedily by exact removal price (wordpolish.State.price with the row's
     vector replaced by ~0 is not exact for removal, so the price is computed directly: F' = F - a_b wv^T),
     with a w refit after each sweep;
  2. place the survivors of each group in the new address slots with the same low address bits l where possible
     (Hungarian; code T then holds with the public words unchanged), re-rounding rows whose l changes;
  3. repair codes C1-C3 per batch with the min-cost decoder anchored at the current words (cost of moving a word
     = GN diag * delta^2), then w refit, then the code-preserving discrete polish (wordpolish.polish).
Writes OUT/two_body.npz for finish.py.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

import gptq
import rlib
import tcost
import wordpolish as WP
from decode import decode_batch
from rlib import N, NA, P


def removal_prices(st):
    """Exact dE2 of deleting each row (no refit)."""
    R, B, C = st.R, st.B, st.C
    rows = np.arange(R * B)
    dA = -st.A
    s = dA @ st.F; q = dA @ st.M
    y = st.Y; n = (dA * dA).sum(1); wn2 = st.wn2
    g = rows // B
    wvec = st.w.reshape(R * B, C)
    GWr = st.GW
    sGw = (s * GWr).sum(1)
    wGw = np.einsum('nc,nc->n', GWr.reshape(R * B, R, C)[rows, g], wvec)
    sw = (dA * y).sum(1); ss = (s * s).sum(1)
    GD = 2 * sGw + n * wGw
    DD = 2 * ss * wn2 + 2 * sw ** 2 + n ** 2 * wn2 ** 2 + 4 * n * sw * wn2
    lin = 2 * (q * y).sum(1) + (dA * q).sum(1) * wn2
    return 2 * GD + DD - 2 * lin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--B', type=int, default=138)
    ap.add_argument('--src', default='', help='coded state.npz (default work/chem/public)')
    ap.add_argument('--polish-seconds', type=int, default=1200)
    ap.add_argument('--w-iters', type=int, default=300)
    a = ap.parse_args()
    torch.set_num_threads(6)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / 'log.txt', 'a')

    def log(s):
        print(s, flush=True); logf.write(s + '\n'); logf.flush()

    ctx = rlib.Ctx(need_ref=False)
    src = np.load(a.src) if a.src else np.load(rlib.ROOT / 'work/chem/public/state.npz')
    words_all = src['angle_words'].astype(np.int64); w = src['w'].astype(np.float64)
    R, B0, C = w.shape
    words = words_all[N:].copy()
    st = WP.State(ctx, words, w)
    log(f'== discrete trim ({R},{B0},{C}) -> ({R},{a.B},{C}); start {st.err()*1e3:.4f} mHa')
    keep = [list(range(B0)) for _ in range(R)]
    d = B0 - a.B
    words3 = words.reshape(R, B0, NA)
    w_full = w.copy()
    for sweep in range(d):
        Wk = np.stack([words3[r][keep[r]] for r in range(R)])
        wk = np.stack([w_full[r][keep[r]] for r in range(R)])
        pr = removal_prices(WP.State(ctx, Wk.reshape(-1, NA), wk)).reshape(R, -1)
        for r in range(R):
            del keep[r][int(np.argmin(pr[r]))]
        Wk = np.stack([words3[r][keep[r]] for r in range(R)])
        wk = np.stack([w_full[r][keep[r]] for r in range(R)])
        wk, e = WP.refit_w(ctx, Wk.reshape(-1, NA), wk, a.w_iters)
        for r in range(R):
            w_full[r][keep[r]] = wk[r]
        log(f'  sweep {sweep}: B={len(keep[0])}, after w refit {e*1e3:.4f} mHa')
    Bn = a.B
    words_k = np.stack([words3[r][keep[r]] for r in range(R)])     # (R,Bn,75)
    w_k = np.stack([w_full[r][keep[r]] for r in range(R)])
    # placement: keep the low address bits l of each survivor
    A = N + R * Bn
    new_words = np.zeros((R * Bn, NA), dtype=np.int64)
    n_moved = 0
    helperA = rlib.helper_target(A)
    for r in range(R):
        old_addr = N + r * B0 + np.array(keep[r]); old_l = old_addr & 15
        new_l = (N + r * Bn + np.arange(Bn)) & 15
        cost = (old_l[:, None] != new_l[None, :]).astype(float)
        i, j = linear_sum_assignment(cost)
        perm = np.empty(Bn, dtype=np.int64); perm[j] = i
        words_k[r] = words_k[r][perm]; w_k[r] = w_k[r][perm]
        n_moved += int(cost[i, j].sum())
    new_words = words_k.reshape(-1, NA)
    # re-round rows whose helper pattern changed (code T)
    bad = (((new_words >> 7) ^ (new_words >> 6)) & 1) != helperA[N:]
    badrows = np.nonzero(bad.any(1))[0]
    if len(badrows):
        u = rlib.decode_np(new_words[badrows] / 128.0, ctx.edges)
        th = rlib.gauge_fix(rlib.angles_from_vectors(u, ctx.edges), ctx.tree, helperA[N:][badrows])
        x = th * 128
        cand = np.round(x).astype(np.int64) % 256
        okT = (((cand >> 7) ^ (cand >> 6)) & 1) == helperA[N:][badrows]
        alt = np.where(x - np.floor(x) < 0.5, np.ceil(x), np.floor(x)).astype(np.int64) % 256
        new_words[badrows] = np.where(okT, cand, alt)
    log(f'  placement: {n_moved} rows changed l; {len(badrows)} rows re-rounded for code T')
    st = WP.State(ctx, new_words, w_k)
    log(f'  before code repair: {st.err()*1e3:.4f} mHa; codes {rlib.check_codes(np.vstack([src["angle_words"][:N], new_words]))}')
    # code repair anchored at the current words
    H = gptq.row_hessians(new_words / 128.0, w_k, ctx.edges)
    hd = np.maximum(np.diagonal(H, axis1=1, axis2=2), 0.0)
    active = np.zeros(A, bool); active[N:] = True
    for k in range(3, 15):
        K = list(range(5 * k, 5 * k + 5))
        tf = np.zeros((A, 5)); tf[N:] = new_words[:, K] / 128.0
        hf = np.zeros((A, 5)); hf[N:] = hd[:, K] + 1e-12
        new_words[:, K] = decode_batch(tf, hf, active, helperA[:, K], coded=True)[N:]
    st = WP.State(ctx, new_words, w_k)
    log(f'  after code repair: {st.err()*1e3:.4f} mHa')
    w_k, e = WP.refit_w(ctx, new_words, w_k, a.w_iters)
    log(f'  w refit: {e*1e3:.4f} mHa')
    np.savez(out / 'two_body_prepolish.npz', words2=new_words, w=w_k, R=R, B=Bn, C=C, error_2=e, cont_error_2=np.nan)
    words_p, w_p, e = WP.polish(ctx, new_words, w_k, rounds=200, seconds=a.polish_seconds, log=log)
    np.savez(out / 'two_body.npz', words2=words_p, w=w_p, R=R, B=Bn, C=C, error_2=e, cont_error_2=np.nan)
    log(f'== done: {e*1e3:.4f} mHa')


if __name__ == '__main__':
    main()
