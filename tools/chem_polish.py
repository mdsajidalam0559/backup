"""L-BFGS polish of a DF-THC factorization on error_2, with vectors parameterized directly (no tree).

Loads a starter-kit trainer output (.npz with U (R,B,N) and W (R,B,C) = lowercase weights) or a previous polish
output, optimizes (U, w) to minimize the verifier's error_2 (float64 Gram expansion), and saves U, w.

Usage: python tools/chem_polish.py IN.npz OUT.npz [--iters 1500] [--chem-dir work/chem]
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

torch.set_default_dtype(torch.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp'); ap.add_argument('out')
    ap.add_argument('--iters', type=int, default=1500)
    ap.add_argument('--chem-dir', default='work/chem')
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    z = np.load(a.inp)
    U0 = z['U'].astype(np.float64); w0 = (z['W'] if 'W' in z.files else z['w']).astype(np.float64)
    R, B, N = U0.shape; C = w0.shape[2]
    st = np.load(Path(a.chem_dir) / 'public' / 'state.npz')
    S = st['S']
    tei = np.load(Path(a.chem_dir) / 'ref_tei_f32.npy').astype(np.float64)
    dg = np.arange(N)
    tei[:, :, dg, dg] += 0.5 * S[:, :, None]
    tei[dg, dg, :, :] += 0.5 * S[None, :, :]
    T = torch.tensor(tei.reshape(N * N, N * N), device=dev); del tei
    TT = float((T * T).sum())
    U = torch.tensor(U0, device=dev, requires_grad=True)
    w = torch.tensor(w0, device=dev, requires_grad=True)

    def f():
        u = U / U.norm(dim=2, keepdim=True)
        X = torch.einsum('rbp,rbq,rbc->rcpq', u, u, w).reshape(R * C, N * N)
        G = X @ X.T
        return TT - 2 * ((X @ T) * X).sum() + (G * G).sum()

    with torch.no_grad():
        print(f'({R},{B},{C}) start error_2 {math.sqrt(max(f().item(), 0)) * 1e3:.3f} mHa', flush=True)
    opt = torch.optim.LBFGS([U, w], lr=1, max_iter=a.iters, history_size=50, tolerance_grad=1e-14,
                            tolerance_change=1e-18, line_search_fn='strong_wolfe')
    t0, n = time.time(), [0]

    def closure():
        opt.zero_grad(); v = f(); v.backward(); n[0] += 1
        if n[0] % 100 == 0:
            print(f'  eval {n[0]}: error_2 {math.sqrt(max(v.item(), 0)) * 1e3:.3f} mHa ({time.time() - t0:.0f} s)', flush=True)
        return v

    opt.step(closure)
    with torch.no_grad():
        e = math.sqrt(max(f().item(), 0))
    print(f'({R},{B},{C}) final error_2 {e * 1e3:.3f} mHa', flush=True)
    np.savez(a.out, U=(U / U.norm(dim=2, keepdim=True)).detach().cpu().numpy(), w=w.detach().cpu().numpy(), error_2=e)


if __name__ == '__main__':
    main()
