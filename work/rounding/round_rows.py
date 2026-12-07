"""Row-block progressive code-aware 8-bit rounding of the two-body rows.

The tree angles of one row have mutually orthogonal Jacobian columns (hyperspherical metric), so a row
cannot compensate its own rounding error; only other rows and w can. Hence round whole 16-address blocks
(all 75 columns, all codes; blocks are the code units, so decoding a block set exactly is independent of
the rest), then re-optimise the still-continuous rows and all w.
  --stages S: blocks sorted by estimated rounding cost (GN diag, descending), split into S stages.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import gptq
import rlib
from decode import decode_batch
from rlib import N, NA
from round_gptq import load_ckpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt'); ap.add_argument('out')
    ap.add_argument('--stages', type=int, default=12)
    ap.add_argument('--iters', type=int, default=120)
    ap.add_argument('--final-iters', type=int, default=500)
    ap.add_argument('--order', default='desc', choices=['desc', 'asc', 'addr'])
    ap.add_argument('--threads', type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / 'log.txt', 'a')

    def log(s):
        print(s, flush=True); logf.write(s + '\n'); logf.flush()

    ctx = rlib.Ctx(need_ref=False)
    U, w = load_ckpt(a.ckpt)
    R, B, C = w.shape
    A = N + R * B
    V2 = R * B
    U2 = U.reshape(-1, N); U2 = U2 / np.linalg.norm(U2, axis=1, keepdims=True)
    helperA = rlib.helper_target(A)
    th = rlib.gauge_fix(rlib.angles_from_vectors(U2, ctx.edges), ctx.tree, helperA[N:])
    model = rlib.TorchModel(ctx, R, B, C)
    e0 = model.err(torch.tensor(th), torch.tensor(w))
    log(f'== {a.ckpt} ({R},{B},{C}) A={A}: continuous {e0*1e3:.4f} mHa; stages {a.stages} order {a.order} iters {a.iters}')
    addr = N + np.arange(V2)
    blk = addr // 16
    blocks = np.unique(blk)
    H = gptq.row_hessians(th, w, ctx.edges)
    hd = np.diagonal(H, axis1=1, axis2=2)
    frac = th * 128 - np.round(th * 128)
    est = (0.5 * hd * (frac / 128) ** 2).sum(1)
    bcost = np.array([est[blk == b].sum() for b in blocks])
    if a.order == 'desc':
        blocks = blocks[np.argsort(-bcost)]
    elif a.order == 'asc':
        blocks = blocks[np.argsort(bcost)]
    stages = np.array_split(blocks, a.stages)
    fixed_row = np.zeros(V2, bool)
    words = np.zeros((V2, NA), dtype=np.int64)
    t0 = time.time()
    hist = []
    for si, sb in enumerate(stages):
        rows = np.isin(blk, sb)
        H = gptq.row_hessians(th, w, ctx.edges)
        hd = np.maximum(np.diagonal(H, axis1=1, axis2=2), 0.0)
        active = np.zeros(A, bool); active[N:][rows] = True
        for k in range(15):
            K = list(range(5 * k, 5 * k + 5))
            tf = np.zeros((A, 5)); tf[N:] = np.mod(th[:, K], 2.0)
            hf = np.zeros((A, 5)); hf[N:] = hd[:, K]
            wk = decode_batch(tf, hf, active, helperA[:, K], coded=(k >= 3))[N:]
            words[np.ix_(rows, K)] = wk[rows]
        th[rows] = words[rows] / 128.0
        fixed_row |= rows
        e_r = model.err(torch.tensor(th), torch.tensor(w))
        mask = np.broadcast_to(~fixed_row[:, None], th.shape).copy()
        iters = a.iters if si < len(stages) - 1 else a.final_iters
        th, w, e, n = rlib.lbfgs(model, th, th, mask, w, iters, opt_th=bool(mask.any()))
        th[fixed_row] = words[fixed_row] / 128.0
        hist.append(dict(stage=si, rows=int(rows.sum()), rounded=e_r * 1e3, reopt=e * 1e3, evals=n, t=time.time() - t0))
        log(f'stage {si:2d} ({int(rows.sum())} rows, {int(fixed_row.sum())}/{V2} fixed): rounded {e_r*1e3:.3f} -> '
            f're-opt {e*1e3:.4f} mHa ({n} evals, {time.time()-t0:.0f} s)')
    np.savez(out / 'two_body.npz', words2=words, w=w, R=R, B=B, C=C, error_2=e, cont_error_2=e0)
    (out / 'two_body_hist.json').write_text(json.dumps(hist, indent=1))


if __name__ == '__main__':
    main()
