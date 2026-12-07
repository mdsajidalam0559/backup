"""Refit the two-body weights w at FIXED angle words (optionally re-quantized to fewer bits) to minimize error_2.

error_2^2 = || sum_l x_l x_l^T - T ||_F^2,  x_l = vec(X_l) = U_rho w_l,  T = (pq|rs) + (S(x)I + I(x)S)/2 as an N^2 x N^2 matrix.
Gradient: d/dw_l = 4 U_rho^T (G - T) x_l with G x_l = sum_m x_m (x_m . x_l).

Usage: python tools/chem_refit_w.py work/chem/public --brot 7 [--iters 300] [--out work/chem/refit_b7.npz]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'data' / 'verifiers'))
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors  # noqa: E402


def requantize(words8: np.ndarray, brot_from: int, brot: int) -> np.ndarray:
    """Nearest words at `brot` bits for theta/pi = word / 2^(brot-1) (angles mod 2 pi)."""
    t = words8.astype(np.float64) / 2.0 ** (brot_from - 1)  # theta/pi in [0, 2)
    return np.round(t * 2.0 ** (brot - 1)).astype(np.int64) % (1 << brot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('state_dir')
    ap.add_argument('--brot', type=int, default=8)
    ap.add_argument('--iters', type=int, default=300)
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    d = Path(a.state_dir)
    st = np.load(d / 'state.npz')
    words, edges, b0 = st['angle_words'], st['tree_edges'], int(st['brot'])
    w0, S = st['w'].astype(np.float64), st['S']
    R, B, C = w0.shape
    N = S.shape[0]
    wq = words if a.brot == b0 else requantize(words, b0, a.brot)
    vec = reconstruct_u_vectors(wq / 2.0 ** (a.brot - 1), edges)
    u = vec[N:].reshape(R, B, N)
    u /= np.linalg.norm(u, axis=2, keepdims=True)
    # U[r]: (N^2, B), column b = vec(u_b u_b^T) (symmetric, so tril symmetrization in the verifier is a no-op).
    U = np.einsum('rbp,rbq->rpqb', u, u).reshape(R, N * N, B)
    tei = np.load(d.parent / 'ref_tei_f32.npy').astype(np.float64)
    dg = np.arange(N)
    tei[:, :, dg, dg] += 0.5 * S[:, :, None]
    tei[dg, dg, :, :] += 0.5 * S[None, :, :]
    T = tei.reshape(N * N, N * N)
    del tei
    TT = float(np.sum(T * T))

    def f_and_g(flat):
        w = flat.reshape(R, B, C)
        Xs = np.einsum('rnb,rbc->rcn', U, w).reshape(R * C, N * N)  # x_l rows
        TX = Xs @ T  # (L, N^2)   T symmetric
        Gm = Xs @ Xs.T  # (L, L)
        f = TT - 2 * np.sum(TX * Xs) + np.sum(Gm * Gm)
        GX = Gm @ Xs  # (L, N^2): row l = sum_m (x_m.x_l) x_m
        D = 4 * (GX - TX)  # d f / d x_l
        g = np.einsum('rnb,rcn->rbc', U, D.reshape(R, C, N * N))
        return f, g.ravel()

    f0, _ = f_and_g(w0.ravel())
    print(f'brot {a.brot}: error_2 with the public w = {np.sqrt(max(f0, 0)) * 1e3:.4f} mHa', flush=True)
    t0 = time.time()
    hist = []

    def cb(xk):
        if len(hist) % 20 == 0:
            fk, _ = f_and_g(xk)
            print(f'  iter {len(hist)}: error_2 {np.sqrt(max(fk, 0)) * 1e3:.4f} mHa  ({time.time() - t0:.0f} s)', flush=True)
        hist.append(1)

    res = minimize(f_and_g, w0.ravel(), jac=True, method='L-BFGS-B', callback=cb,
                   options=dict(maxiter=a.iters, maxcor=30, ftol=1e-16, gtol=1e-12))
    e2 = np.sqrt(max(res.fun, 0))
    print(f'final error_2 = {e2 * 1e3:.4f} mHa after {res.nit} iterations ({time.time() - t0:.0f} s): {res.message}')
    if a.out:
        np.savez(a.out, w=res.x.reshape(R, B, C), words=wq, brot=a.brot, error_2=e2)


if __name__ == '__main__':
    main()
