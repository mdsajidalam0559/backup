"""Code-aware 8-bit rounding library for dfthcsos DF-THC tables (sandbox work/rounding).

Pieces:
  * Ctx: reference data (official verifier imports), the packed target M, tree, fixed shifts.
  * official_metrics(): the verifier's own evaluate_dfthc_angle_words / evaluate_dfthc_vectors.
  * Word codes inferred from maoxin123 v27 (CC0; external/maoxin_4030, loaded words via circuit simulation):
      T  : all 75 columns, bit7 ^ bit6 == HELPER[t % 5](low 4 address bits), HELPER = l0l1, l0l2, l1l2, l0l3, l1l3
      C1 : columns 15..74 (batches 3..14), bit 0 of every word is affine in the 4 low address bits, per 16-row block
      C2 : batches 3..14, XOR over the batch's 5 words of bit 1 is affine per block
      C3 : batches 3..14, XOR over the batch's 5 words of bit 2 has degree <= 2 per block
  * Givens-tree gauge fixing (exact, error-free) so that every continuous angle sits in the half circle
    that code T allows; vec2angles from tools/chem_vec2angles.py (our own code).
  * torch loss (packed Gram form, float64) with angles partly frozen, and the Gauss-Newton diagonal cost model.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/home/sajid/Work/google_quantum_ai')
sys.path.insert(0, str(ROOT / 'data' / 'verifiers'))
sys.path.insert(0, str(ROOT / 'tools'))
from dfthcsos import verify as V  # noqa: E402
from dfthcsos.scoreinfra import dfthc_math as DM  # noqa: E402
from chem_vec2angles import angles_from_vectors  # noqa: E402

torch.set_default_dtype(torch.float64)
N = 76
NA = N - 1
IU = np.triu_indices(N)
P = len(IU[0])
SQ2 = np.where(IU[0] == IU[1], 1.0, np.sqrt(2.0))
LOWS = np.arange(16)
HELPER_MONO = [3, 5, 6, 9, 10]          # l0l1, l0l2, l1l2, l0l3, l1l3 (bit masks of low address bits)
CODED_BATCHES = range(3, 15)


# ---------------------------------------------------------------------------------------------------------------
# Codes
# ---------------------------------------------------------------------------------------------------------------

def mono(mask, l):
    return ((l & mask) == mask).astype(np.int64)


def helper_target(A):
    """(A, 75) required bit7^bit6 for each row/column."""
    l = np.arange(A) & 15
    return np.stack([mono(HELPER_MONO[t % 5], l) for t in range(NA)], axis=1)


def _tables(maxdeg):
    mons = [m for m in range(16) if bin(m).count('1') <= maxdeg]
    tabs = np.zeros((1 << len(mons), 16), dtype=np.int64)
    for s in range(1 << len(mons)):
        f = np.zeros(16, dtype=np.int64)
        for i, m in enumerate(mons):
            if s >> i & 1:
                f ^= mono(m, LOWS)
        tabs[s] = f
    return tabs


AFF = _tables(1)     # (32, 16)
QUAD = _tables(2)    # (2048, 16)


def _anf16(f):
    f = f.copy()
    for b in range(4):
        for x in range(16):
            if x & (1 << b):
                f[..., x] ^= f[..., x ^ (1 << b)]
    return f


def deg_ok(bits, A, maxdeg):
    """bits (A,) -> True if every 16-row block (restricted to real rows) is of low degree <= maxdeg."""
    nb = -(-A // 16)
    f = np.zeros(nb * 16, dtype=np.int64); f[:A] = bits
    c = _anf16(f.reshape(nb, 16))
    deg = np.array([bin(m).count('1') for m in range(16)])
    det = np.ones((nb, 16), bool); r = A - 16 * (nb - 1); det[nb - 1, r:] = False
    return not c[:, deg > maxdeg][det[:, deg > maxdeg]].any()


def check_codes(words, verbose=False):
    """Return dict of violations of the codes T, C1, C2, C3 on an (A,75) word table."""
    W = np.asarray(words, dtype=np.int64); A = len(W)
    out = {}
    hb = ((W >> 7) ^ (W >> 6)) & 1
    out['T'] = int((hb != helper_target(A)).sum())
    out['C1'] = [t for t in range(15, 75) if not deg_ok(W[:, t] & 1, A, 1)]
    out['C2'] = [b for b in CODED_BATCHES if not deg_ok(np.bitwise_xor.reduce((W[:, 5 * b:5 * b + 5] >> 1) & 1, axis=1), A, 1)]
    out['C3'] = [b for b in CODED_BATCHES if not deg_ok(np.bitwise_xor.reduce((W[:, 5 * b:5 * b + 5] >> 2) & 1, axis=1), A, 2)]
    out['ok'] = out['T'] == 0 and not out['C1'] and not out['C2'] and not out['C3']
    if verbose:
        print('codes:', out)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Tree + gauges
# ---------------------------------------------------------------------------------------------------------------

class Tree:
    def __init__(self, edges):
        self.edges = np.asarray(edges, dtype=np.int64)
        self.out = [[] for _ in range(N)]
        self.inn = [-1] * N
        for t, (p, c) in enumerate(self.edges):
            self.out[p].append(t)
            self.inn[c] = t


def decode_np(theta_pi, edges):
    return DM.reconstruct_u_vectors(theta_pi, edges)


def gauge_fix(theta_pi, tree, target):
    """Exact sign gauges (u u^T unchanged) moving every angle into the half circle allowed by code T.

    theta_pi (V,75) in units of pi; target (V,75) required helper bit (0: cos>=0 side [-1/2,1/2), 1: [1/2,3/2)).
    Moves: parent flip (e_{k-1} -> 1 - theta, e_k -> theta + 1) toggles both sides; child flip
    (in(p) -> -theta, first out-edge -> theta + 1) toggles e_1 alone (root: global sign, theta + 1).
    """
    th = np.mod(np.asarray(theta_pi, dtype=np.float64), 2.0).copy()

    def side(x):
        return (np.mod(x + 0.5, 2.0) >= 1.0).astype(np.int64)   # 1 if theta/pi in [1/2, 3/2)

    # Children before parents: a child flip at p touches in(p), an out-edge of parent(p), fixed later.
    order = sorted(range(N), key=lambda v: -tree.inn[v])     # root (inn = -1) last
    for p in order:
        outs = tree.out[p]
        if not outs:
            continue
        for k in range(len(outs) - 1, 0, -1):
            e, ep = outs[k], outs[k - 1]
            bad = side(th[:, e]) != target[:, e]
            th[bad, ep] = 1.0 - th[bad, ep]
            th[bad, e] = th[bad, e] + 1.0
        e1 = outs[0]
        bad = side(th[:, e1]) != target[:, e1]
        th[bad, e1] = th[bad, e1] + 1.0
        if tree.inn[p] >= 0:
            ei = tree.inn[p]
            th[bad, ei] = -th[bad, ei]
        th = np.mod(th, 2.0)
    assert (side(th) == target).all()
    return th


def allowed_word(w, target_bit):
    return ((((w >> 7) ^ (w >> 6)) & 1) == target_bit)


# ---------------------------------------------------------------------------------------------------------------
# Reference context and official metrics
# ---------------------------------------------------------------------------------------------------------------

class Ctx:
    def __init__(self, need_ref=True):
        st = np.load(ROOT / 'work/chem/public/state.npz')
        self.edges = st['tree_edges'].astype(np.int64)
        self.tree = Tree(self.edges)
        self.S = st['S'].astype(np.float64)
        self.beta_1 = float(st['beta_1'])
        self.W_pub = st['W'].astype(np.float64)
        self.public_words = st['angle_words'].astype(np.int64)
        self.public_w = st['w'].astype(np.float64)
        self.energy_upper = float(V.UPPER_ENERGY)
        if need_ref:
            self.ref = V.load_reference(V.check_fcidump())
            fs = V.load_fixed_shifts()
            S2 = np.asarray(DM.symmetric_from_lower(fs['Hsym_lower'], N), dtype=np.float64)
            assert np.array_equal(S2, self.S)
            assert abs(self.beta_1 - (float(fs['H1_I']) - 0.5 * float(np.trace(S2)))) < 1e-12
            self.h1_thc = self.ref['oei'] - 0.5 * np.einsum('prrq->pq', self.ref['tei'])
            self.h1_base = self.h1_thc - 0.5 * self.ref['electrons'] * self.S + self.beta_1 * np.eye(N)
        z = np.load(os.environ.get('OPTLAB_MS', str(ROOT / 'work/optlab/Ms.npz')))
        self.Ms = np.ascontiguousarray(z['Ms'])
        self.MM = float(np.sum(self.Ms * self.Ms))

    def metrics_words(self, words, w, Woff):
        return DM.evaluate_dfthc_angle_words(np.asarray(words, dtype=np.int64), w, Woff, self.S, self.beta_1, self.ref,
                                            brot=8, tree_edges=self.edges, energy_upper=self.energy_upper)

    def metrics_vectors(self, vectors, w, Woff):
        return DM.evaluate_dfthc_vectors(vectors, w, Woff, self.S, self.beta_1, self.ref,
                                         energy_upper=self.energy_upper)

    def h1prime(self, U2, w, Woff):
        """h1' from unit two-body vectors U2 (R,B,N)."""
        X = DM.reconstruct_x(U2, w)
        X = np.tril(X) + np.swapaxes(np.tril(X, k=-1), -1, -2)
        return self.h1_base - np.einsum('rc,rcpq->pq', Woff, X)


def packed_err(U2, w, Ms, MM):
    """error_2 in Ha, packed Gram form (numpy)."""
    U2 = U2 / np.linalg.norm(U2, axis=-1, keepdims=True)
    A = U2[..., IU[0]] * U2[..., IU[1]] * SQ2
    F = np.einsum('rbp,rbc->prc', A, w).reshape(P, -1)
    G = F.T @ F
    return math.sqrt(max(np.sum(G * G) - 2 * np.sum(F * (Ms @ F)) + MM, 0.0))


# ---------------------------------------------------------------------------------------------------------------
# torch model of the two-body loss on angles
# ---------------------------------------------------------------------------------------------------------------

class TorchModel:
    def __init__(self, ctx, R, B, C):
        self.R, self.B, self.C = R, B, C
        self.edges = ctx.edges
        self.M = torch.from_numpy(ctx.Ms)
        self.MM = ctx.MM
        self.iu0 = torch.from_numpy(IU[0]); self.iu1 = torch.from_numpy(IU[1])
        self.sq2 = torch.from_numpy(SQ2)

    def decode(self, th):
        """th (V,75) theta/pi -> (V,N)."""
        Vn = th.shape[0]
        cols = [torch.zeros(Vn, dtype=th.dtype) for _ in range(N)]
        cols[0] = torch.ones(Vn, dtype=th.dtype)
        c, s = torch.cos(math.pi * th), torch.sin(math.pi * th)
        for t, (p, q) in enumerate(self.edges):
            a, b = cols[p], cols[q]
            cols[p] = c[:, t] * a - s[:, t] * b
            cols[q] = s[:, t] * a + c[:, t] * b
        return torch.stack(cols, dim=1)

    def amat(self, U):
        return U[:, self.iu0] * U[:, self.iu1] * self.sq2

    def F(self, th, w):
        A = self.amat(self.decode(th)).reshape(self.R, self.B, P)
        return torch.einsum('rbp,rbc->prc', A, w).reshape(P, -1)

    def loss(self, th, w):
        F = self.F(th, w)
        G = F.T @ F
        return (G * G).sum() - 2 * (F * (self.M @ F)).sum() + self.MM

    def err(self, th, w):
        with torch.no_grad():
            return math.sqrt(max(self.loss(th, w).item(), 0.0))

    def gn_diag(self, th, w, cols):
        """Gauss-Newton diagonal of error_2^2 w.r.t. theta/pi for every row and each column in `cols`.

        h = 4 (|a'|^2 |y|^2 + (a'.y)^2), a' = d vec_packed(u u^T)/d(theta/pi), y = F w_b (group columns)."""
        R, B, C = self.R, self.B, self.C
        with torch.no_grad():
            U = self.decode(th)
            F = self.F(th, w).reshape(P, R, C)
            Y = torch.einsum('prc,rbc->rbp', F, w).reshape(R * B, P)
            ynorm2 = (Y * Y).sum(1)
        out = torch.zeros(th.shape[0], len(cols))
        for j, t in enumerate(cols):
            tang = torch.zeros_like(th); tang[:, t] = 1.0
            _, dU = torch.func.jvp(self.decode, (th,), (tang,))
            with torch.no_grad():
                dA = (dU[:, self.iu0] * U[:, self.iu1] + U[:, self.iu0] * dU[:, self.iu1]) * self.sq2
                out[:, j] = 4 * ((dA * dA).sum(1) * ynorm2 + (dA * Y).sum(1) ** 2)
        return out.numpy()


def lbfgs(model, th_free, th_fix, mask, w, iters, log=None, opt_w=True, opt_th=True):
    """Optimize free angles (mask True) and w.  Returns th (full), w, error."""
    th_var = torch.tensor(np.where(mask, th_free, 0.0), requires_grad=opt_th)
    w_var = torch.tensor(w, requires_grad=opt_w)
    fix = torch.tensor(np.where(mask, 0.0, th_fix))
    m = torch.tensor(mask)
    params = [p for p, o in ((th_var, opt_th), (w_var, opt_w)) if o]
    opt = torch.optim.LBFGS(params, lr=1, max_iter=iters, history_size=30, tolerance_grad=1e-15,
                            tolerance_change=1e-20, line_search_fn='strong_wolfe')
    cnt = [0]

    def closure():
        opt.zero_grad()
        th = torch.where(m, th_var, fix)
        f = model.loss(th, w_var)
        f.backward()
        cnt[0] += 1
        return f

    opt.step(closure)
    with torch.no_grad():
        th = torch.where(m, th_var, fix)
        e = math.sqrt(max(model.loss(th, w_var).item(), 0.0))
    return th.detach().numpy(), w_var.detach().numpy(), e, cnt[0]
