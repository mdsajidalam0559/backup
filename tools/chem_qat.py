"""Quantization-aware refit of the DF-THC two-body factors: angles (theta/pi per tree edge) and weights w.

Objective: error_2^2 = || sum_l x_l x_l^T - T ||_F^2 (the verifier's error_2), via the Gram expansion in float64:
  TT - 2 sum_l x_l^T T x_l + || X X^T ||_F^2,   x_l = vec(sum_b w_bl u_b u_b^T),  u_b = Givens-tree decode of theta_b.

Phases:
  --mode continuous : optimize theta and w freely from the public start; report the continuous floor.
  --mode quantize --brot B : progressive rounding. Each stage rounds the `--frac` of still-free angles whose
      distance to the B-bit grid is smallest, freezes them, then re-optimizes the free angles and all w.

Runs on CUDA when available (use float64; a P100 is ideal), else CPU.
Usage: python tools/chem_qat.py STATE_DIR --mode continuous [--iters 300] [--out file.npz]
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

torch.set_default_dtype(torch.float64)


def decode(theta_pi: torch.Tensor, edges: np.ndarray, N: int) -> torch.Tensor:
    """(V, N-1) theta/pi -> (V, N) unit vectors, the verifier's tree recursion (A3)."""
    V = theta_pi.shape[0]
    cols = [torch.zeros(V, dtype=theta_pi.dtype, device=theta_pi.device) for _ in range(N)]
    cols[0] = torch.ones(V, dtype=theta_pi.dtype, device=theta_pi.device)
    th = math.pi * theta_pi
    c, s = torch.cos(th), torch.sin(th)
    for t, (p, q) in enumerate(edges):
        a, b = cols[p], cols[q]
        cols[p] = c[:, t] * a - s[:, t] * b
        cols[q] = s[:, t] * a + c[:, t] * b
    return torch.stack(cols, dim=1)


class Problem:
    def __init__(self, state_dir: Path, device: str):
        st = np.load(state_dir / 'state.npz')
        self.edges = st['tree_edges'].astype(np.int64)
        self.brot0 = int(st['brot'])
        S = st['S']
        self.R, self.B, self.C = st['w'].shape
        self.N = S.shape[0]
        N = self.N
        words = st['angle_words'][N:]  # two-body rows only
        self.theta0 = torch.tensor(words / 2.0 ** (self.brot0 - 1), device=device)
        self.w0 = torch.tensor(st['w'], device=device)
        tei = np.load(state_dir.parent / 'ref_tei_f32.npy').astype(np.float64)
        dg = np.arange(N)
        tei[:, :, dg, dg] += 0.5 * S[:, :, None]
        tei[dg, dg, :, :] += 0.5 * S[None, :, :]
        self.T = torch.tensor(tei.reshape(N * N, N * N), device=device)
        del tei
        self.TT = float((self.T * self.T).sum())

    def f(self, theta: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        R, B, C, N = self.R, self.B, self.C, self.N
        u = decode(theta, self.edges, N).reshape(R, B, N)
        X = torch.einsum('rbp,rbq,rbc->rcpq', u, u, w).reshape(R * C, N * N)
        TX = X @ self.T
        G = X @ X.T
        return self.TT - 2 * (TX * X).sum() + (G * G).sum()


def optimize(prob, theta, w, free_mask, iters, label, log_every=25):
    theta = theta.clone().requires_grad_(True)
    w = w.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([theta, w], lr=1, max_iter=iters, history_size=30, tolerance_grad=1e-14,
                            tolerance_change=1e-18, line_search_fn='strong_wolfe')
    fixed = theta.detach().clone()
    t0, count = time.time(), [0]

    def closure():
        opt.zero_grad()
        th = torch.where(free_mask, theta, fixed) if free_mask is not None else theta
        val = prob.f(th, w)
        val.backward()
        count[0] += 1
        if count[0] % log_every == 0:
            print(f'  [{label}] eval {count[0]}: error_2 {math.sqrt(max(val.item(), 0)) * 1e3:.4f} mHa ({time.time() - t0:.0f} s)', flush=True)
        return val

    opt.step(closure)
    with torch.no_grad():
        th = torch.where(free_mask, theta, fixed) if free_mask is not None else theta
        val = prob.f(th, w).item()
    return th.detach(), w.detach(), math.sqrt(max(val, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('state_dir')
    ap.add_argument('--mode', choices=['continuous', 'quantize'], default='continuous')
    ap.add_argument('--brot', type=int, default=7)
    ap.add_argument('--iters', type=int, default=300)
    ap.add_argument('--stages', type=int, default=8)
    ap.add_argument('--stage-iters', type=int, default=150)
    ap.add_argument('--init', default='', help='npz with theta, w to start from (e.g. a continuous result)')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device', dev, flush=True)
    prob = Problem(Path(a.state_dir), dev)
    theta, w = prob.theta0, prob.w0
    if a.init:
        z = np.load(a.init)
        theta, w = torch.tensor(z['theta'], device=dev), torch.tensor(z['w'], device=dev)
    with torch.no_grad():
        print(f'start: error_2 {math.sqrt(max(prob.f(theta, w).item(), 0)) * 1e3:.4f} mHa', flush=True)
    if a.mode == 'continuous':
        theta, w, e2 = optimize(prob, theta, w, None, a.iters, 'continuous')
        print(f'continuous floor (this run): error_2 {e2 * 1e3:.4f} mHa', flush=True)
    else:
        scale = 2.0 ** (a.brot - 1)
        free = torch.ones_like(theta, dtype=torch.bool)
        n_total = free.numel()
        for s in range(a.stages):
            remaining = int(free.sum())
            k = remaining if s == a.stages - 1 else int(math.ceil(remaining / (a.stages - s)))
            q = torch.round(theta * scale) / scale
            dist = torch.where(free, (theta - q).abs(), torch.full_like(theta, float('inf')))
            idx = torch.topk(dist.ravel(), k, largest=False).indices
            th = theta.clone().ravel()
            th[idx] = q.ravel()[idx]
            theta = th.reshape(theta.shape)
            fr = free.clone().ravel()
            fr[idx] = False
            free = fr.reshape(free.shape)
            theta, w, e2 = optimize(prob, theta, w, free, a.stage_iters, f'stage {s + 1}/{a.stages}')
            print(f'stage {s + 1}: rounded {n_total - int(free.sum())}/{n_total} angles to {a.brot} bits, '
                  f'error_2 {e2 * 1e3:.4f} mHa', flush=True)
        words = (torch.round(theta * scale).long() % (1 << a.brot)).cpu().numpy()
        if a.out:
            np.savez(a.out, words2=words, w=w.cpu().numpy(), brot=a.brot, error_2=e2)
    if a.out and a.mode == 'continuous':
        np.savez(a.out, theta=theta.cpu().numpy(), w=w.cpu().numpy(), error_2=e2)


if __name__ == '__main__':
    main()
