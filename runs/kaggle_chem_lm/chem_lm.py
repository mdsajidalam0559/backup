"""Matrix-free Levenberg-Marquardt (Gauss-Newton + CG) for the DF-THC error_2 least-squares problem.

Residual r(U, w) = sum_l x_l x_l^T - T  (N^2 x N^2, the verifier's error_2 = ||r||_F),
x_l = vec(sum_b w_bl u_b u_b^T), u_b = U_b / |U_b|. Each step solves (J^T J + lam D) d = -J^T r by conjugate gradients,
with J v and J^T u from torch.func (forward- and reverse-mode), never forming J. D = diag scaling (identity here).
Damping lam adapts: accept and shrink on decrease, reject and grow otherwise.

Usage: python tools/chem_lm.py IN.npz OUT.npz [--steps 10] [--cg 30] [--lam 1e-3] [--chem-dir work/chem]
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.func import jvp, vjp

torch.set_default_dtype(torch.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp'); ap.add_argument('out')
    ap.add_argument('--steps', type=int, default=10)
    ap.add_argument('--cg', type=int, default=30)
    ap.add_argument('--lam', type=float, default=1e-3)
    ap.add_argument('--chem-dir', default='work/chem')
    ap.add_argument('--probes', type=int, default=8, help='Hutchinson probes for diag(J^T J)')
    ap.add_argument('--marquardt', action='store_true', help='damping lam * diag(J^T J) instead of lam * I')
    ap.add_argument('--precond', action='store_true', help='Jacobi-preconditioned CG')
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    z = np.load(a.inp)
    U0 = z['U'].astype(np.float64); w0 = (z['W'] if 'W' in z.files else z['w']).astype(np.float64)
    R, B, N = U0.shape; C = w0.shape[2]
    st = np.load(Path(a.chem_dir) / 'public' / 'state.npz'); S = st['S']
    tei = np.load(Path(a.chem_dir) / 'ref_tei_f32.npy').astype(np.float64)
    dg = np.arange(N)
    tei[:, :, dg, dg] += 0.5 * S[:, :, None]; tei[dg, dg, :, :] += 0.5 * S[None, :, :]
    T = torch.tensor(tei.reshape(N * N, N * N), device=dev); del tei
    nU = R * B * N

    def unpack(p):
        return p[:nU].reshape(R, B, N), p[nU:].reshape(R, B, C)

    def residual(p):
        U, w = unpack(p)
        u = U / U.norm(dim=2, keepdim=True)
        X = torch.einsum('rbp,rbq,rbc->rcpq', u, u, w).reshape(R * C, N * N)
        return X.T @ X - T

    p = torch.tensor(np.concatenate([U0.ravel(), w0.ravel()]), device=dev)
    r = residual(p); f = float((r * r).sum())
    print(f'({R},{B},{C}) start error_2 {math.sqrt(f) * 1e3:.4f} mHa, params {p.numel():,}', flush=True)
    lam = a.lam
    t0 = time.time()
    for step in range(a.steps):
        _, vjp_fn = vjp(residual, p)
        g = vjp_fn(r)[0]  # J^T r

        def gn(v):
            _, Jv = jvp(residual, (p,), (v,))
            return vjp_fn(Jv)[0]

        # Diagonal of J^T J by Hutchinson probes (refreshed every step), used for Marquardt-scaled damping
        # (lam * diag) and as a Jacobi preconditioner.
        diag = torch.zeros_like(p)
        for _ in range(a.probes):
            z = torch.randint(0, 2, p.shape, device=p.device, dtype=p.dtype) * 2 - 1
            diag += z * gn(z)
        diag = (diag / a.probes).clamp_min(1e-12 * float(diag.abs().mean()) + 1e-30)
        Dm = diag if a.marquardt else torch.ones_like(p)

        def A(v):
            return gn(v) + lam * Dm * v

        Minv = 1.0 / (diag + lam * Dm) if a.precond else torch.ones_like(p)
        # Preconditioned CG on (J^T J + lam D) d = -g
        d = torch.zeros_like(p); res = -g.clone(); zv = Minv * res; pdir = zv.clone()
        rz = float((res * zv).sum()); g2 = float((g * g).sum())
        for _ in range(a.cg):
            Ap = A(pdir); alpha = rz / float((pdir * Ap).sum())
            d += alpha * pdir; res -= alpha * Ap
            if float((res * res).sum()) < 1e-20 * g2:
                break
            zv = Minv * res; rz_new = float((res * zv).sum())
            pdir = zv + (rz_new / rz) * pdir; rz = rz_new
        r_new = residual(p + d); f_new = float((r_new * r_new).sum())
        if f_new < f:
            p = p + d; r = r_new; f = f_new; lam = max(lam / 3, 1e-9); tag = 'accept'
        else:
            lam *= 4; tag = 'reject'
        print(f'step {step + 1}: {tag}, error_2 {math.sqrt(f) * 1e3:.4f} mHa, lam {lam:.1e} ({time.time() - t0:.0f} s)', flush=True)
    U, w = unpack(p)
    np.savez(a.out, U=(U / U.norm(dim=2, keepdim=True)).cpu().numpy(), w=w.cpu().numpy(), error_2=math.sqrt(f))


if __name__ == '__main__':
    main()
