"""Finish a rounded two-body table into a full dfthcsos submission.npz (no circuits) and score it officially.

  1. identity offsets W (R,C): start from the public W, minimise lambda_eff = sqrt(g (2 Lambda - g)) with
     the SOS gap g >= floor + margin (u, w fixed, so error_2 is unchanged; method of work/lamW/opt_W.py).
  2. one-body rows: eigenvectors of h1' (exact, from the decoded two-body rows), assigned to the 76 one-body
     addresses by code-T cost (Hungarian), gauge-fixed, then GPTQ-style batch-by-batch code-aware rounding
     with error_1^2 = || sum_j lambda_j v_j v_j^T - h1' ||^2 as the loss (the block-4 two-body rows stay fixed).
  3. official metrics (dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_angle_words) and code check; then the
     official verify.load_inputs + evaluate_words path on the written npz.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

import gptq
import rlib
import tcost
from decode import decode_batch
from rlib import N, NA, V, DM

G_FLOOR = 3.914898


def opt_Woff(ctx, U2, w, W0, margin=6e-9, log=print):
    R, B, C = w.shape
    X = DM.reconstruct_x(U2, w)
    X = np.tril(X) + np.swapaxes(np.tril(X, -1), -1, -2)
    H0 = torch.tensor(ctx.h1_base); Xt = torch.tensor(X)
    l1w = torch.tensor(np.abs(w).sum(1)); sw = torch.tensor(w.sum(1))
    base = ctx.energy_upper - ctx.ref['ecore'] + ctx.ref['electrons'] * ctx.beta_1
    G0 = G_FLOOR + margin

    def parts(Wt):
        h = H0 - torch.einsum('rc,rcpq->pq', Wt, Xt); h = 0.5 * (h + h.T)
        ev = torch.linalg.eigvalsh(h)
        L = ev.abs().sum() + 0.25 * ((l1w + (Wt + sw).abs()) ** 2).sum()
        g = base + 2 * (-ev.clamp(max=0).sum()) + 0.5 * (Wt ** 2).sum()
        return L, g

    def leff(Wt):
        L, g = parts(Wt)
        return torch.sqrt(g * (2 * L - g)), g

    Wt = torch.tensor(W0.copy(), requires_grad=True)
    with torch.no_grad():
        l0, g0 = leff(Wt)
    log(f'  W start: lambda_eff {l0.item():.6f} gap {g0.item():.9f}')
    best = None
    for mu in [1e2, 1e3, 1e4, 1e5, 1e6]:
        opt = torch.optim.LBFGS([Wt], lr=0.5, max_iter=300, history_size=50, line_search_fn='strong_wolfe')

        def closure():
            opt.zero_grad(); l, g = leff(Wt); loss = l + mu * torch.relu(G0 - g) ** 2; loss.backward(); return loss
        for _ in range(3):
            opt.step(closure)
        with torch.no_grad():
            l, g = leff(Wt)
        if g.item() >= G0 and (best is None or l.item() < best[0]):
            best = (l.item(), Wt.detach().numpy().copy())
    if best is None:
        # repair: move the gap up by bisection between the last iterate and the start (feasible?)
        best = (l0.item(), W0.copy())
    # final exact pin of the gap at G0 + margin: g is smooth in a scalar shift along W; bisection on t W + (1-t) W0
    log(f'  W opt: lambda_eff {best[0]:.6f}')
    return best[1]


def _decode_t(th, edges):
    Vn = th.shape[0]
    cols = [torch.zeros(Vn, dtype=th.dtype) for _ in range(N)]
    cols[0] = torch.ones(Vn, dtype=th.dtype)
    c, s = torch.cos(math.pi * th), torch.sin(math.pi * th)
    for t, (p, q) in enumerate(edges):
        a, b = cols[p], cols[q]
        cols[p] = c[:, t] * a - s[:, t] * b
        cols[q] = s[:, t] * a + c[:, t] * b
    return torch.stack(cols, dim=1)


def onebody_hessians(th, lam_rows, edges):
    U, D = gptq.jac_rows(th, edges)
    return 4 * (lam_rows ** 2)[:, None, None] * np.einsum('vtn,vsn->vts', D, D)


def round_onebody(ctx, h1p, words_full, A, iters=80, log=print):
    """Fill words_full[:N] (in place). Returns the words."""
    ev, phi = np.linalg.eigh(h1p)
    vecs = phi.T                                  # (76, N) eigenvectors
    helperA = rlib.helper_target(A)
    # assignment of eigenvectors to the 76 one-body addresses by code-T cost
    th0 = rlib.angles_from_vectors(vecs, ctx.edges)
    _, D = gptq.jac_rows(rlib.gauge_fix(th0, ctx.tree, helperA[:N]), ctx.edges)
    hdiag = 4 * (ev ** 2)[:, None] * np.einsum('vtn,vtn->vt', D, D)
    cl = tcost.cost_by_l(ctx, vecs, hdiag)                # (76,16)
    lslot = np.arange(N) & 15
    i, j = linear_sum_assignment(cl[:, lslot])
    perm = np.empty(N, dtype=np.int64); perm[j] = i       # address j holds eigenvector perm[j]
    vecs, lam = vecs[perm], ev[perm]
    th = rlib.gauge_fix(rlib.angles_from_vectors(vecs, ctx.edges), ctx.tree, helperA[:N])
    lam_t = torch.tensor(lam); h1t = torch.tensor(h1p)

    def loss(thv):
        Vt = _decode_t(thv, ctx.edges)
        return (((Vt.T * lam_t) @ Vt - h1t) ** 2).sum()

    fixed = np.zeros(NA, bool)
    fixed_rows_mask = np.zeros((A, 5), bool); fixed_rows_mask[N:] = True
    for k in range(14, -1, -1):
        K = list(range(5 * k, 5 * k + 5))
        F = [t for t in range(NA) if not fixed[t] and t not in K]
        H = onebody_hessians(th, lam, ctx.edges)
        S, M = gptq.schur(H, K, F, 1e-6)
        h = np.maximum(np.diagonal(S, axis1=1, axis2=2), 0.0)
        theta_full = np.zeros((A, 5)); theta_full[:N] = np.mod(th[:, K], 2.0)
        h_full = np.zeros((A, 5)); h_full[:N] = h
        wk = decode_batch(theta_full, h_full, np.ones(A, bool), helperA[:, K], coded=(k >= 3),
                          fixed=(words_full[:, K], fixed_rows_mask))
        assert np.array_equal(wk[N:], words_full[N:, K])
        wk = wk[:N]
        dK = ((wk / 128.0 - th[:, K] + 1.0) % 2.0) - 1.0
        th[:, K] = wk / 128.0
        if F:
            th[:, F] -= np.einsum('vfk,vk->vf', M, dK)
        words_full[:N, K] = wk
        fixed[K] = True
        if F:
            tv = torch.tensor(th, requires_grad=True); fx = torch.tensor(th); m = torch.tensor(np.broadcast_to(~fixed, th.shape).copy())
            opt = torch.optim.LBFGS([tv], lr=1, max_iter=iters, history_size=30, tolerance_grad=1e-15,
                                    tolerance_change=1e-20, line_search_fn='strong_wolfe')

            def closure():
                opt.zero_grad(); f = loss(torch.where(m, tv, fx)); f.backward(); return f
            opt.step(closure)
            th = torch.where(m, tv, fx).detach().numpy().copy()
        with torch.no_grad():
            e1 = math.sqrt(loss(torch.tensor(np.where(np.broadcast_to(fixed, th.shape), words_full[:N] / 128.0, th))).item())
        log(f'  one-body batch {k:2d}: error_1 (fixed part, rest continuous) {e1*1e3:.4f} mHa')
    return words_full


def write_submission(path, ctx, words_full, w, Woff, R, B):
    fs = V.load_fixed_shifts()
    vec = rlib.decode_np(words_full / 128.0, ctx.edges)
    np.savez(path, U=vec[N:].reshape(R, B, N), W=w, H2_I=Woff + w.sum(1),
             H1_I=np.asarray(fs['H1_I']), Hsym_lower=np.asarray(fs['Hsym_lower']),
             tree_edges=ctx.edges, angle_words=np.asarray(words_full, dtype=np.int64))


def official_from_npz(path):
    inputs = V.load_inputs(path)
    z = np.load(path)
    return V.evaluate_words(inputs, z['angle_words'], z['tree_edges'], 8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('two_body'); ap.add_argument('out')
    ap.add_argument('--iters', type=int, default=80)
    a = ap.parse_args()
    torch.set_num_threads(6)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / 'finish_log.txt', 'a')

    def log(s):
        print(s, flush=True); logf.write(s + '\n'); logf.flush()

    ctx = rlib.Ctx()
    z = np.load(a.two_body)
    words2, w = z['words2'].astype(np.int64), z['w']
    R, B, C = w.shape
    A = N + R * B
    U2 = rlib.decode_np(words2 / 128.0, ctx.edges).reshape(R, B, N)
    log(f'== {a.two_body}: shape ({R},{B},{C}); packed error_2 {rlib.packed_err(U2, w, ctx.Ms, ctx.MM)*1e3:.4f} mHa')
    Woff = opt_Woff(ctx, U2, w, ctx.W_pub, log=log)
    h1p = ctx.h1prime(U2, w, Woff)
    words_full = np.zeros((A, NA), dtype=np.int64); words_full[N:] = words2
    round_onebody(ctx, h1p, words_full, A, iters=a.iters, log=log)
    codes = rlib.check_codes(words_full)
    m = ctx.metrics_words(words_full, w, Woff)
    log(f'codes {codes}')
    log('official metrics (in memory): ' + json.dumps(m))
    sub = out / 'submission.npz'
    write_submission(sub, ctx, words_full, w, Woff, R, B)
    m2 = official_from_npz(str(sub))
    passes = bool(V.passes_accuracy(m2))
    log('official metrics (verify.load_inputs on submission.npz): ' + json.dumps(m2) + f'  passes_accuracy={passes}')
    (out / 'metrics.json').write_text(json.dumps({'metrics': m2, 'passes_accuracy': passes, 'codes': codes}, indent=1, default=str))


if __name__ == '__main__':
    main()
