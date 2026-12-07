"""Progressive code-aware 8-bit rounding of the two-body rows of a continuous DF-THC checkpoint.

  checkpoint (U (R,B,N), W = THC weights w (R,B,C))  ->  vec2angles  ->  exact gauge fix into code T half circles
  for each batch (5 columns) in --order:
      Gauss-Newton diagonal costs at the current point -> min-cost codewords (decode.decode_batch) -> freeze
      L-BFGS on all still-continuous angles and all w (--iters evaluations)
  final w-only L-BFGS (--final-iters)
Writes OUT/two_body.npz: words2 (R*B,75), w, theta (continuous, last), log.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import rlib
from rlib import N, NA
from decode import decode_batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt'); ap.add_argument('out')
    ap.add_argument('--order', default='14,13,12,11,10,9,8,7,6,5,4,3,2,1,0')
    ap.add_argument('--iters', type=int, default=150)
    ap.add_argument('--final-iters', type=int, default=400)
    ap.add_argument('--pre-iters', type=int, default=0)
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--no-reopt', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / 'log.txt', 'a')

    def log(s):
        print(s, flush=True); logf.write(s + '\n'); logf.flush()

    ctx = rlib.Ctx(need_ref=False)
    z = np.load(a.ckpt)
    U, w = z['U'].astype(np.float64), z['W'].astype(np.float64)
    R, B, C = w.shape
    A = N + R * B
    U2 = U.reshape(-1, N); U2 = U2 / np.linalg.norm(U2, axis=1, keepdims=True)
    helper = rlib.helper_target(A)[N:]
    th = rlib.gauge_fix(rlib.angles_from_vectors(U2, ctx.edges), ctx.tree, helper)
    model = rlib.TorchModel(ctx, R, B, C)
    e0 = model.err(torch.tensor(th), torch.tensor(w))
    log(f'== {a.ckpt} shape ({R},{B},{C}) A={A}: continuous error_2 {e0*1e3:.4f} mHa')
    fixed = np.zeros_like(th, dtype=bool)
    words = np.zeros(th.shape, dtype=np.int64)
    if a.pre_iters:
        th, w, e, n = rlib.lbfgs(model, th, th, ~fixed, w, a.pre_iters)
        log(f'pre-polish: {e*1e3:.4f} mHa ({n} evals)')
    hist = []
    t0 = time.time()
    order = [int(x) for x in a.order.split(',')]
    for k in order:
        cols = list(range(5 * k, 5 * k + 5))
        h = model.gn_diag(torch.tensor(th), torch.tensor(w), cols)
        thk = np.mod(th[:, cols], 2.0)
        # decode on the full address range (one-body rows inactive)
        theta_full = np.zeros((A, 5)); theta_full[N:] = thk
        h_full = np.zeros((A, 5)); h_full[N:] = h
        active = np.zeros(A, bool); active[N:] = True
        wk = decode_batch(theta_full, h_full, active, rlib.helper_target(A)[:, cols], coded=(k >= 3))[N:]
        words[:, cols] = wk
        fixed[:, cols] = True
        th[:, cols] = wk / 128.0
        e_round = model.err(torch.tensor(th), torch.tensor(w))
        if not a.no_reopt:
            th, w, e, n = rlib.lbfgs(model, th, th, ~fixed, w, a.iters)
        else:
            e, n = e_round, 0
        th[fixed] = (words / 128.0)[fixed]
        hist.append({'batch': k, 'after_round': e_round * 1e3, 'after_reopt': e * 1e3, 'evals': n,
                     'elapsed': time.time() - t0})
        log(f'batch {k:2d}: rounded -> {e_round*1e3:.4f}, re-opt -> {e*1e3:.4f} mHa ({n} evals, {time.time()-t0:.0f} s)')
    th = words / 128.0
    _, w, e, n = rlib.lbfgs(model, th, th, np.zeros_like(fixed), w, a.final_iters, opt_th=False)
    log(f'final w refit: {e*1e3:.4f} mHa ({n} evals)')
    np.savez(out / 'two_body.npz', words2=words, w=w, R=R, B=B, C=C, error_2=e, cont_error_2=e0)
    (out / 'two_body_hist.json').write_text(json.dumps(hist, indent=1))


if __name__ == '__main__':
    main()
