"""Per-row Gauss-Newton Hessians of error_2^2 w.r.t. the 75 tree angles (theta/pi units), analytic.

For row b (group r): a_b = packed vec(u u^T); y_b = F w_b = packed vec(Y_b), Y_b = sum_c w_bc X_rc.
GN: H_b = 4 ( <a'_t,a'_t'> |y_b|^2 + (a'_t.y_b)(a'_t'.y_b) ),  <a'_t,a'_t'> = 2 du_t.du_t',  a'_t.y_b = 2 du_t.(Y_b u_b).
Y_b u_b = sum_b' (w_b.w_b') (u_b.u_b') u_b'   and  |y_b|^2 = w_b^T (W^T ((U U^T)^2) W) w_b  (within the group).
du_t from a hand-written forward-mode pass through the verifier's Givens recursion.
"""
from __future__ import annotations

import numpy as np

from rlib import N, NA


def jac_rows(th, edges):
    """th (V,75) theta/pi -> U (V,N), D (V,75,N) = dU/d(theta_t/pi)."""
    V = th.shape[0]
    u = np.zeros((V, N)); u[:, 0] = 1.0
    D = np.zeros((V, NA, N))
    c, s = np.cos(np.pi * th), np.sin(np.pi * th)
    for t, (p, q) in enumerate(edges):
        ct, st = c[:, t:t + 1], s[:, t:t + 1]
        up, uq = u[:, p].copy(), u[:, q].copy()
        Dp, Dq = D[:, :, p].copy(), D[:, :, q].copy()
        D[:, :, p] = ct * Dp - st * Dq
        D[:, :, q] = st * Dp + ct * Dq
        u[:, p] = c[:, t] * up - s[:, t] * uq
        u[:, q] = s[:, t] * up + c[:, t] * uq
        D[:, t, p] += np.pi * (-s[:, t] * up - c[:, t] * uq)
        D[:, t, q] += np.pi * (c[:, t] * up - s[:, t] * uq)
    return u, D


def row_hessians(th, w, edges):
    """(V,75,75) GN Hessians of error_2^2 (theta/pi units)."""
    R, B, C = w.shape
    U, D = jac_rows(th, edges)
    U3 = U.reshape(R, B, N)
    z = np.zeros((R, B, N)); y2 = np.zeros((R, B))
    for r in range(R):
        G = U3[r] @ U3[r].T
        Kr = (w[r] @ w[r].T) * G
        z[r] = Kr @ U3[r]
        Gw = w[r].T @ (G * G) @ w[r]
        y2[r] = np.einsum('bc,cd,bd->b', w[r], Gw, w[r])
    z = z.reshape(-1, N); y2 = y2.reshape(-1)
    g = np.einsum('vtn,vn->vt', D, z)
    H = 8 * y2[:, None, None] * np.einsum('vtn,vsn->vts', D, D) + 16 * g[:, :, None] * g[:, None, :]
    return H


def schur(H, K, F, damp=1e-9):
    """Per-row Schur complement on columns K given free columns F, and the compensation map.
    Returns S (V,|K|,|K|) and M (V,|F|,|K|) with delta_F = -M delta_K."""
    HKK = H[:, K][:, :, K]
    if len(F) == 0:
        return HKK, np.zeros((H.shape[0], 0, len(K)))
    HFF = H[:, F][:, :, F]
    HFK = H[:, F][:, :, K]
    lam = damp * np.maximum(np.trace(H, axis1=1, axis2=2) / H.shape[1], 1e-30)
    HFF = HFF + lam[:, None, None] * np.eye(len(F))[None]
    M = np.linalg.solve(HFF, HFK)
    S = HKK - np.einsum('vfk,vfl->vkl', HFK, M)
    return S, M
