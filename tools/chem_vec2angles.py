"""Convert unit factor vectors to Givens-tree angles (exact inverse of the verifier's tree recursion).

The verifier builds u from e_0 by applying, in edge order, (u_p, u_c) <- (cos t u_p - sin t u_c, sin t u_p + cos t u_c);
since u_c = 0 before its own edge, node p hands amplitude to its children one edge at a time. Given a target unit
vector, each child c must receive the signed amplitude A_c = norm of u over c's subtree (we choose A_c >= 0), and
the amplitude left at p after its last child edge must equal u_p. Solved per node, backwards over its children.

Library: angles_from_vectors(U, edges) -> theta/pi in [0, 2), shape (V, N-1).
CLI: python tools/chem_vec2angles.py POLISH.npz OUT_DIR [--brot 8]  (writes OUT_DIR/state.npz from work/chem/public,
     with the two-body rows replaced, plus OUT_DIR/init.npz holding the continuous theta and w for tools/chem_qat.py)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'data' / 'verifiers'))
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors  # noqa: E402


def angles_from_vectors(U: np.ndarray, edges: np.ndarray) -> np.ndarray:
    U = np.asarray(U, dtype=np.float64)
    U = U / np.linalg.norm(U, axis=1, keepdims=True)
    V, N = U.shape
    edges = np.asarray(edges, dtype=np.int64)
    children = [[] for _ in range(N)]  # (edge index, child) in edge order
    for t, (p, c) in enumerate(edges):
        children[p].append((t, c))
    # Subtree membership via post-order.
    order, stack = [], [0]
    while stack:
        v = stack.pop(); order.append(v); stack.extend(c for _, c in children[v])
    sub_sq = U ** 2
    mass_sq = sub_sq.copy()
    for v in reversed(order):
        for _, c in children[v]:
            mass_sq[:, v] += mass_sq[:, c]
    M = np.sqrt(np.maximum(mass_sq, 0.0))  # (V, N): norm of u over the subtree of each node
    theta = np.zeros((V, N - 1))
    for p in range(N):
        ch = children[p]
        if not ch:
            continue
        d = len(ch)
        # Amplitude each child must receive: a leaf keeps exactly what it receives (signed u_c); an internal node
        # receives its subtree norm (>= 0) and sets its own sign through its last child edge.
        T = np.stack([M[:, c] if children[c] else U[:, c] for _, c in ch], axis=1)  # (V, d)
        r = np.zeros((V, d + 1))
        r[:, d] = U[:, p]
        for j in range(d - 1, 0, -1):
            r[:, j] = np.sqrt(r[:, j + 1] ** 2 + T[:, j] ** 2)
        r[:, 0] = M[:, p]  # amplitude arriving at p (>= 0; 1 at the root)
        for j, (t, _) in enumerate(ch):
            theta[:, t] = np.arctan2(T[:, j], r[:, j + 1]) if j < d - 1 else np.arctan2(T[:, j], r[:, d])
            # Check the remaining amplitude consistency: r_j = cos * r_{j-1}, A = sin * r_{j-1}.
    return (theta / np.pi) % 2.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('polish'); ap.add_argument('out')
    ap.add_argument('--brot', type=int, default=8)
    a = ap.parse_args()
    z = np.load(a.polish)
    U, w = z['U'], z['w']
    R, B, N = U.shape
    st = dict(np.load(ROOT / 'work/chem/public/state.npz'))
    edges = st['tree_edges']
    th = angles_from_vectors(U.reshape(-1, N), edges)
    back = reconstruct_u_vectors(th, edges)
    err = np.abs(back - U.reshape(-1, N) / np.linalg.norm(U.reshape(-1, N), axis=1, keepdims=True)).max()
    print(f'round-trip max |u - decode(angles(u))| = {err:.2e}')
    assert err < 1e-9, 'inverse tree recursion failed'
    words = np.round(th * 2 ** (a.brot - 1)).astype(np.int64) % (1 << a.brot)
    st['angle_words'] = np.concatenate([st['angle_words'][:N], words])
    st['w'] = w
    st['brot'] = a.brot
    Path(a.out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(a.out) / 'state.npz', **st)
    np.savez(Path(a.out) / 'init.npz', theta=th, w=w)
    print(f'wrote {a.out}/state.npz and init.npz for shape ({R},{B},{w.shape[2]})')


if __name__ == '__main__':
    main()
