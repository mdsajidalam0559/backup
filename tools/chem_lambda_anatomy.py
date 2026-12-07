"""Break down Lambda, E_SOS and E_gap of an extracted chemistry state (tools/chem_extract.py).

Usage: python tools/chem_lambda_anatomy.py work/chem/public
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
st = np.load(d / 'state.npz')
oei = np.load(d.parent / 'ref_oei.npy')
tei = np.load(d.parent / 'ref_tei_f32.npy').astype(np.float64)
w, W, S, beta1 = st['w'], st['W'], st['S'], float(st['beta_1'])
ecore, eta, Eup = float(st['ecore']), int(st['electrons']), float(st['energy_upper'])
R, B, C = w.shape
N = oei.shape[0]
vec = st['vectors']
u = vec[N:].reshape(R, B, N)
u = u / np.linalg.norm(u, axis=2, keepdims=True)
X = np.einsum('rbp,rbq,rbc->rcpq', u, u, w)
X = np.tril(X) + np.swapaxes(np.tril(X, -1), -1, -2)
h1_thc = oei - 0.5 * np.einsum('prrq->pq', tei)
h1p = h1_thc - 0.5 * eta * S + beta1 * np.eye(N) - np.einsum('rc,rcpq->pq', W, X)
ev = np.linalg.eigvalsh(h1p)
lam1 = np.abs(ev).sum()
neg = -ev[ev < 0].sum()
l1w = np.abs(w).sum(axis=1)                 # (R, C): sum_b |w_b|
sw = w.sum(axis=1)                          # (R, C): sum_b w_b
wB = W + sw
lam2_terms = 0.25 * (l1w + np.abs(wB)) ** 2
lam2 = lam2_terms.sum()
base = Eup - ecore + eta * beta1
gap = base + 2 * neg + 0.5 * (W ** 2).sum()
print(f'R,B,C = {R},{B},{C}  N={N}  eta={eta}')
print(f'Lambda = {lam1 + lam2:.4f} = lambda_h1 {lam1:.4f} + lambda_h2 {lam2:.4f}')
print(f'h1prime eigenvalues: {np.sum(ev > 0)} positive (sum {ev[ev>0].sum():.4f}), '
      f'{np.sum(ev < 0)} negative (sum {-neg:.4f}); trace {ev.sum():.4f}')
print(f'E_gap = base {base:.6f} + 2*neg {2*neg:.6f} + 0.5|W|^2 {0.5*(W**2).sum():.6f} = {gap:.6f} '
      f'(floor 3.914898)')
print(f'lambda_eff = {np.sqrt(gap * (2 * (lam1 + lam2) - gap)):.6f}')
print(f'sign mixing: sum|w| = {l1w.sum():.4f}, |sum w| = {np.abs(sw).sum():.4f}, '
      f'|w_B| total = {np.abs(wB).sum():.4f}, |W| total = {np.abs(W).sum():.4f}')
print(f'fraction of w entries exactly 0: {np.mean(w == 0):.3f}; per (rho,c) nonzero b: '
      f'min {int((w != 0).sum(1).min())} median {int(np.median((w != 0).sum(1)))} max {int((w != 0).sum(1).max())}')
# Top lambda_h2 contributors.
order = np.argsort(lam2_terms.ravel())[::-1]
cum = np.cumsum(lam2_terms.ravel()[order]) / lam2
print('lambda_h2 concentration: top 10% of (rho,c) terms hold '
      f'{cum[int(0.1 * R * C) - 1]:.3f}; top 25% hold {cum[int(0.25 * R * C) - 1]:.3f}')
print('per-rho lambda_h2:', np.round(lam2_terms.sum(1), 3))
# Ideal (unconstrained) lower bounds on the two-body one-norm from the target tensor.
tei_s = tei.copy()
dg = np.arange(N)
tei_s[:, :, dg, dg] += 0.5 * S[:, :, None]
tei_s[dg, dg, :, :] += 0.5 * S[None, :, :]
M = tei_s.reshape(N * N, N * N)
M = 0.5 * (M + M.T)
mev, mvec = np.linalg.eigh(M)
print(f'target supermatrix (pq|rs)+T(S): {np.sum(mev > 1e-6)} positive, {np.sum(mev < -1e-6)} negative eigenvalues; '
      f'most negative {mev.min():.4e}')
# DF bound: lambda_DF = 1/4 sum_l (sum_k |eig_k(L_l)|)^2 with L_l = sqrt(mev_l) * reshape(vec_l)
pos = mev > 1e-10
lam_df = 0.0
for l in np.flatnonzero(pos):
    Ll = np.sqrt(mev[l]) * mvec[:, l].reshape(N, N)
    Ll = 0.5 * (Ll + Ll.T)
    lam_df += 0.25 * (2 * np.abs(np.linalg.eigvalsh(Ll)).sum()) ** 2
print(f'exact double-factorization two-body one-norm (no truncation, W=0, |w_B|=sum|w|): {lam_df:.3f}')
