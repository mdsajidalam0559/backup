"""GPTQ-style progressive code-aware 8-bit rounding of the two-body rows of a continuous DF-THC checkpoint.

  checkpoint (U, W=w) -> vec2angles -> exact gauge fix into code-T half circles
  for each batch k in --order:
      per-row 75x75 Gauss-Newton Hessians (gptq.row_hessians)
      Schur complement on the batch's 5 columns given the still-free columns -> diag costs
      min-cost codeword decode (decode.decode_batch: T, C1, C2, C3)
      closed-form compensation of the free angles: delta_F = -H_FF^-1 H_FK delta_K
      L-BFGS (--iters evals) on free angles + all w
  final w-only L-BFGS.
Writes OUT/two_body.npz (words2 (R*B,75), w, ...).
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


def load_ckpt(path):
    z = np.load(path)
    if 'U' in z.files:
        return z['U'].astype(np.float64), z['W'].astype(np.float64)
    R = int(z['R'])
    return (np.stack([z[f'U_{r}'] for r in range(R)]).astype(np.float64),
            np.stack([z[f'W_{r}'] for r in range(R)]).astype(np.float64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt'); ap.add_argument('out')
    ap.add_argument('--order', default='14,13,12,11,10,9,8,7,6,5,4,3,2,1,0')
    ap.add_argument('--iters', type=int, default=60)
    ap.add_argument('--iters-last', type=int, default=150, help='evals after each of the last 3 batches')
    ap.add_argument('--final-iters', type=int, default=400)
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--damp', type=float, default=1e-6)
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
    U2 = U.reshape(-1, N); U2 = U2 / np.linalg.norm(U2, axis=1, keepdims=True)
    helperA = rlib.helper_target(A)
    th = rlib.gauge_fix(rlib.angles_from_vectors(U2, ctx.edges), ctx.tree, helperA[N:])
    model = rlib.TorchModel(ctx, R, B, C)
    e0 = model.err(torch.tensor(th), torch.tensor(w))
    log(f'== {a.ckpt} shape ({R},{B},{C}) A={A}: continuous error_2 {e0*1e3:.4f} mHa; order {a.order}')
    fixed = np.zeros(NA, dtype=bool)
    words = np.zeros(th.shape, dtype=np.int64)
    order = [int(x) for x in a.order.split(',')]
    hist = []
    t0 = time.time()
    for i, k in enumerate(order):
        K = list(range(5 * k, 5 * k + 5))
        F = [t for t in range(NA) if not fixed[t] and t not in K]
        H = gptq.row_hessians(th, w, ctx.edges)
        S, M = gptq.schur(H, K, F, a.damp)
        h = np.maximum(np.diagonal(S, axis1=1, axis2=2), 0.0)
        theta_full = np.zeros((A, 5)); theta_full[N:] = np.mod(th[:, K], 2.0)
        h_full = np.zeros((A, 5)); h_full[N:] = h
        active = np.zeros(A, bool); active[N:] = True
        wk = decode_batch(theta_full, h_full, active, helperA[:, K], coded=(k >= 3))[N:]
        dK = ((wk / 128.0 - th[:, K] + 1.0) % 2.0) - 1.0
        pred = 0.5 * np.einsum('vk,vkl,vl->', dK, S, dK)
        th[:, K] = wk / 128.0
        e_noc = model.err(torch.tensor(th), torch.tensor(w))
        if F:
            th[:, F] -= np.einsum('vfk,vk->vf', M, dK)
        words[:, K] = wk
        fixed[K] = True
        e_round = model.err(torch.tensor(th), torch.tensor(w))
        iters = a.iters if i < len(order) - 3 else a.iters_last
        mask = np.broadcast_to(~fixed, th.shape).copy()
        th, w, e, n = rlib.lbfgs(model, th, th, mask, w, iters)
        th[:, fixed] = (words / 128.0)[:, fixed]
        hist.append(dict(batch=k, no_comp=e_noc * 1e3, comp=e_round * 1e3, pred=float(np.sqrt(max(e0**2, 0) + pred)) * 1e3,
                         reopt=e * 1e3, evals=n, elapsed=time.time() - t0))
        log(f'batch {k:2d}: rounded {e_noc*1e3:.3f} -> compensated {e_round*1e3:.3f} -> L-BFGS {e*1e3:.4f} mHa '
            f'({n} evals, {time.time()-t0:.0f} s)')
    th = words / 128.0
    _, w, e, n = rlib.lbfgs(model, th, th, np.zeros(th.shape, bool), w, a.final_iters, opt_th=False)
    log(f'final w refit: {e*1e3:.4f} mHa ({n} evals); codes {rlib.check_codes(np.vstack([np.zeros((N, NA), np.int64) + rlib.helper_target(A)[:N] * 64, words]))["ok"]}')
    np.savez(out / 'two_body.npz', words2=words, w=w, R=R, B=B, C=C, error_2=e, cont_error_2=e0)
    (out / 'two_body_hist.json').write_text(json.dumps(hist, indent=1))


if __name__ == '__main__':
    main()
