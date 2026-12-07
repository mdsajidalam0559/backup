"""Fast DF-THC error_2 optimizer: exact block updates of the weights (ALS) alternated with L-BFGS on the vectors.

error_2^2 = ||T||^2 - 2 sum_l x_l^T T x_l + sum_{l,m} (x_l . x_m)^2,  x_l = U_rho(l) w_l,  U_rho = [vec(u_b u_b^T)]_b.
With Grams A_rho = U_rho^T T U_rho and K_{rho,rho'}[b,b'] = (u_b^rho . u_b'^rho')^2 everything is B x B algebra.

Weight block update (exact): for term l in group rho, with y_m = K_{rho,rho(m)} w_m,
  minimize ||E||^2 - 2 w^T A w + (w^T K w)^2,  A = A_rho - sum_{m != l} y_m y_m^T,  K = K_{rho,rho}
  -> stationary A w = mu K w with mu = w^T K w; best is the largest generalized eigenvalue mu > 0,
     w = sqrt(mu) v with v^T K v = 1 (or w = 0 if mu <= 0). The objective never increases.

Usage: python tools/chem_als.py IN.npz OUT.npz [--rounds 20] [--u-iters 60] [--chem-dir work/chem]
IN.npz: trainer output (U, W) or a previous output (U, w).
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import scipy.linalg as sla
import torch

torch.set_default_dtype(torch.float64)


def load_T(chem_dir: Path):
    st = np.load(chem_dir / 'public' / 'state.npz')
    S = st['S']; N = S.shape[0]
    tei = np.load(chem_dir / 'ref_tei_f32.npy').astype(np.float64)
    dg = np.arange(N)
    tei[:, :, dg, dg] += 0.5 * S[:, :, None]
    tei[dg, dg, :, :] += 0.5 * S[None, :, :]
    return tei.reshape(N * N, N * N)


class Model:
    def __init__(self, U, w, T):
        self.T = T; self.TT = float(np.sum(T * T))
        self.set_U(U); self.w = w.copy()

    def set_U(self, U):
        self.U = U / np.linalg.norm(U, axis=2, keepdims=True)
        R, B, N = self.U.shape
        self.R, self.B, self.N = R, B, N
        Uv = np.einsum('rbp,rbq->rbpq', self.U, self.U).reshape(R, B, N * N)
        self.A = np.stack([Uv[r] @ (self.T @ Uv[r].T) for r in range(R)])  # (R, B, B)
        D = np.einsum('rbp,sdp->rsbd', self.U, self.U)
        self.K = D * D  # (R, R, B, B)

    def error2(self):
        R = self.R; w = self.w
        f = self.TT - 2 * np.einsum('rbc,rbd,rdc->', w, self.A, w)
        G = np.einsum('rbc,rsbd,sde->rcse', w, self.K, w)  # (R, C, R, C)
        return math.sqrt(max(f + np.sum(G * G), 0.0))

    def als_sweep(self):
        R, B = self.R, self.B
        C = self.w.shape[2]
        for r in range(R):
            Kr = self.K[r, r] + 1e-12 * np.eye(B)
            for c in range(C):
                Y = np.einsum('sbd,sdc->sbc', self.K[r], self.w).reshape(R, B, C)  # y_m for all m (rho', c')
                Ysum = np.einsum('sbc,sdc->bd', Y, Y)
                y_l = Y[r, :, c]
                A = self.A[r] - (Ysum - np.outer(y_l, y_l))
                mu, V = sla.eigh(A, Kr, subset_by_index=[B - 1, B - 1])
                self.w[r, :, c] = math.sqrt(mu[0]) * V[:, 0] if mu[0] > 0 else 0.0

    def u_lbfgs(self, iters):
        R, B, N = self.R, self.B, self.N
        T = torch.tensor(self.T)
        U = torch.tensor(self.U, requires_grad=True)
        w = torch.tensor(self.w)
        TT = self.TT
        opt = torch.optim.LBFGS([U], lr=1, max_iter=iters, history_size=30, line_search_fn='strong_wolfe',
                                tolerance_grad=1e-14, tolerance_change=1e-18)

        def closure():
            opt.zero_grad()
            u = U / U.norm(dim=2, keepdim=True)
            X = torch.einsum('rbp,rbq,rbc->rcpq', u, u, w).reshape(-1, N * N)
            G = X @ X.T
            v = TT - 2 * ((X @ T) * X).sum() + (G * G).sum()
            v.backward()
            return v

        opt.step(closure)
        self.set_U(U.detach().numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp'); ap.add_argument('out')
    ap.add_argument('--rounds', type=int, default=20)
    ap.add_argument('--u-iters', type=int, default=60)
    ap.add_argument('--chem-dir', default='work/chem')
    a = ap.parse_args()
    z = np.load(a.inp)
    U = z['U'].astype(np.float64); w = (z['W'] if 'W' in z.files else z['w']).astype(np.float64)
    T = load_T(Path(a.chem_dir))
    m = Model(U, w, T)
    t0 = time.time()
    print(f'shape {tuple(w.shape[:2]) + (w.shape[2],)}: start error_2 {m.error2() * 1e3:.3f} mHa', flush=True)
    for k in range(a.rounds):
        m.als_sweep()
        e_w = m.error2()
        if a.u_iters:
            m.u_lbfgs(a.u_iters)
        e_u = m.error2()
        print(f'round {k + 1}: after weight sweep {e_w * 1e3:.3f} mHa, after vector L-BFGS {e_u * 1e3:.3f} mHa '
              f'({time.time() - t0:.0f} s)', flush=True)
        np.savez(a.out, U=m.U, w=m.w, error_2=e_u)


if __name__ == '__main__':
    main()
