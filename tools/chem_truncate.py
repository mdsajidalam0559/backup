"""Locality test: truncate each two-body vector to its top-m orbitals, renormalize, refit w, report error_2.

Also reports what fraction of tree angles would be exactly zero after truncation (edges into subtrees that carry no
weight), using the public tree.

Usage: python tools/chem_truncate.py work/chem/public --m 6 8 12 16 --iters 300
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))


def target_matrix(d: Path, S: np.ndarray) -> np.ndarray:
    tei = np.load(d.parent / 'ref_tei_f32.npy').astype(np.float64)
    N = S.shape[0]; dg = np.arange(N)
    tei[:, :, dg, dg] += 0.5 * S[:, :, None]
    tei[dg, dg, :, :] += 0.5 * S[None, :, :]
    return tei.reshape(N * N, N * N)


def refit(u, w0, T, iters):
    R, B, N = u.shape
    C = w0.shape[2]
    U = np.einsum('rbp,rbq->rpqb', u, u).reshape(R, N * N, B)
    TT = float(np.sum(T * T))

    def fg(flat):
        w = flat.reshape(R, B, C)
        X = np.einsum('rnb,rbc->rcn', U, w).reshape(R * C, N * N)
        TX = X @ T; G = X @ X.T
        f = TT - 2 * np.sum(TX * X) + np.sum(G * G)
        D = 4 * (G @ X - TX)
        return f, np.einsum('rnb,rcn->rbc', U, D.reshape(R, C, N * N)).ravel()

    res = minimize(fg, w0.ravel(), jac=True, method='L-BFGS-B', options=dict(maxiter=iters, maxcor=30))
    return np.sqrt(max(res.fun, 0)), res.x.reshape(w0.shape)


def zero_angle_fraction(u: np.ndarray, edges: np.ndarray) -> float:
    """Edges whose child subtree carries no weight need angle exactly 0 (the rest of the subtree stays 0)."""
    N = u.shape[1]
    children = {p: [] for p in range(N)}
    for p, c in edges:
        children[int(p)].append(int(c))
    order = []
    stack = [0]
    while stack:
        v = stack.pop(); order.append(v); stack.extend(children[v])
    sub = {}
    for v in reversed(order):
        sub[v] = [v] + [x for c in children[v] for x in sub[c]]
    zero = 0
    for p, c in edges:
        zero += np.sum(np.all(u[:, sub[int(c)]] == 0, axis=1))
    return zero / (len(edges) * len(u))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('state_dir')
    ap.add_argument('--m', type=int, nargs='+', default=[6, 8, 12, 16])
    ap.add_argument('--iters', type=int, default=300)
    a = ap.parse_args()
    d = Path(a.state_dir)
    st = np.load(d / 'state.npz')
    N = st['S'].shape[0]
    w0 = st['w']; R, B, C = w0.shape
    u0 = st['vectors'][N:].reshape(R, B, N)
    u0 = u0 / np.linalg.norm(u0, axis=2, keepdims=True)
    T = target_matrix(d, st['S'])
    e_full, _ = refit(u0, w0, T, 0)
    print(f'untruncated: error_2 {e_full * 1e3:.3f} mHa', flush=True)
    for m in a.m:
        u = u0.copy()
        idx = np.argsort(np.abs(u), axis=2)[:, :, :-m]
        np.put_along_axis(u, idx, 0.0, axis=2)
        u /= np.linalg.norm(u, axis=2, keepdims=True)
        e0, _ = refit(u, w0, T, 0)
        e, _ = refit(u, w0, T, a.iters)
        zf = zero_angle_fraction(u.reshape(-1, N), st['tree_edges'])
        print(f'top-{m} orbitals: error_2 {e0 * 1e3:.2f} mHa before refit, {e * 1e3:.2f} mHa after w refit; '
              f'angles forced exactly 0 on the public tree: {zf:.1%}', flush=True)


if __name__ == '__main__':
    main()
