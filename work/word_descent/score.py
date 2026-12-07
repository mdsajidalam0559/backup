"""Closed-form word-move scorer at fixed weights.

L(words) = lambda_eff + y1*e1sq/T1^2 + y2*e2sq/T2^2 - y3*gap, y = KKT multipliers of the weight refit at the
start point (least squares on the free weights).  Single word moves are evaluated EXACTLY at fixed weights
(new u vector from the tree; eigh of the rank-2 updated h; e2sq by the rank-3 update formula).
"""
import sys, math, numpy as np, torch
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/tbchem_w30')
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/word_descent')
torch.set_num_threads(3)
torch.set_default_dtype(torch.float64)
from model import Model, IU, SQ2, P, N
from dfthcsos.scoreinfra import dfthc_math as DM
from wlib import live_mask

DEL = 0.0
T1 = T2 = 0.02


def tree_u(words_row, edges):
    v = np.zeros(76); v[0] = 1.0
    th = np.pi * words_row / 64.0
    for j, (p, c) in enumerate(edges):
        pv, cv = v[p], v[c]
        cs, sn = math.cos(th[j]), math.sin(th[j])
        v[p] = cs * pv - sn * cv; v[c] = sn * pv + cs * cv
    return v


def tree_u_batch(W, edges):
    n = W.shape[0]
    v = np.zeros((n, 76)); v[:, 0] = 1.0
    th = np.pi * W / 64.0
    for j, (p, c) in enumerate(edges):
        pv = v[:, p].copy(); cv = v[:, c].copy()
        cs, sn = np.cos(th[:, j]), np.sin(th[:, j])
        v[:, p] = cs * pv - sn * cv; v[:, c] = sn * pv + cs * cv
    return v


class Scorer:
    def __init__(self, src):
        self.m = m = Model(src)
        self.words = m.z['angle_words'].astype(np.int64).copy()
        self.edges = m.z['tree_edges']
        self.live = live_mask(self.words, self.edges)
        self.w = m.w0; self.W = m.W0
        self.a = np.einsum('rc,rbc->rb', self.W, self.w)
        self.R, self.B, self.C = m.R, m.B, m.C
        self.kkt()
        self.set_u(m.V1.copy(), m.U2.copy())

    # ---------------- KKT multipliers at the start point -----------------
    def kkt(self):
        m = self.m
        w = torch.tensor(self.w, requires_grad=True); W = torch.tensor(self.W, requires_grad=True)
        r = m.metrics_t(w, W)
        outs = [r['leff'], r['e1sq'] / T1 ** 2, r['e2sq'] / T2 ** 2, -r['gap']]
        G = []
        for k, o in enumerate(outs):
            gw, gW = torch.autograd.grad(o, (w, W), retain_graph=k < 3, allow_unused=True)
            gW = torch.zeros_like(W) if gW is None else gW
            G.append(np.concatenate([gw.numpy().ravel(), gW.numpy().ravel()]))
        free = np.concatenate([(self.w != 0).ravel(), np.ones(self.W.size, bool)])
        J = np.stack(G[1:])[:, free]; gf = G[0][free]
        y, *_ = np.linalg.lstsq(J.T, -gf, rcond=None)
        self.y = y
        self.kkt_res = np.linalg.norm(gf + J.T @ y) / np.linalg.norm(gf)
        self.base = dict(leff=r['leff'].item(), e1=math.sqrt(r['e1sq'].item()), e2=math.sqrt(r['e2sq'].item()),
                         gap=r['gap'].item(), Lam=r['Lam'].item())

    # ---------------- state ----------------
    def set_u(self, V1, U2):
        m = self.m
        self.V1 = V1; self.U2 = U2
        self.h = m.H0 - np.einsum('rb,rbp,rbq->pq', self.a, U2, U2)
        self.h = 0.5 * (self.h + self.h.T)
        A = U2[:, :, IU[0]] * U2[:, :, IU[1]] * SQ2           # (R,B,P)
        self.A = A
        F = np.einsum('rbp,rbc->prc', A, self.w).reshape(P, -1)
        self.F = F
        R0 = F @ F.T - m.M.numpy()
        self.R0 = R0
        # g_rb = F_r w_rb  (P vector) for every (r,b)
        Fr = F.reshape(P, self.R, self.C)
        self.g = np.einsum('prc,rbc->rbp', Fr, self.w)        # (R,B,P)
        self.R0g = np.einsum('pq,rbq->rbp', R0, self.g)       # (R,B,P)
        self.wn2 = (self.w ** 2).sum(2)                       # (R,B)
        self.e2sq = (R0 * R0).sum()
        self.wconst = 0.25 * ((np.abs(self.w).sum(1) + np.abs(self.W + self.w.sum(1))) ** 2).sum()
        m_ = self.m
        self.econst = m_.ecore - m_.eta * m_.beta - 0.5 * (self.W ** 2).sum()
        self.L0, self.parts0 = self.L_from(self.h, self.V1, self.e2sq)

    def L_from(self, h, V1, e2sq):
        m = self.m
        ev, phi = np.linalg.eigh(h)
        lam_rows = ev[m.pair]
        Q = (V1.T * lam_rows) @ V1
        e1sq = ((Q - h) ** 2).sum()
        Lam = np.abs(ev).sum() + self.wconst
        Esos = self.econst - (np.abs(ev).sum() - ev.sum())
        gap = m.Eu - Esos
        leff = math.sqrt(gap * (2 * Lam - gap))
        y = self.y
        L = leff + y[0] * e1sq / T1 ** 2 + y[1] * e2sq / T2 ** 2 - y[2] * gap
        return L, (leff, e1sq, e2sq, gap)

    def de2_move(self, r, b, unew):
        """exact e2sq change when U2[r,b] -> unew"""
        Anew = unew[IU[0]] * unew[IU[1]] * SQ2
        dA = Anew - self.A[r, b]
        g = self.g[r, b]; w2 = self.wn2[r, b]
        # Delta = dA g^T + g dA^T + w2 dA dA^T
        t1 = 2 * (2 * dA @ self.R0g[r, b] + w2 * dA @ (self.R0 @ dA))
        dd = dA @ dA; dg = dA @ g; gg = g @ g
        # ||Delta||^2
        nD = 2 * dd * gg + 2 * dg * dg + w2 * w2 * dd * dd + 4 * w2 * dd * dg
        return t1 + nD

    def eval_move(self, addr, newrow):
        """exact L change (fixed weights) when address addr gets word row newrow."""
        unew = tree_u(newrow, self.edges)
        if addr < N:
            V1 = self.V1.copy(); V1[addr] = unew
            L, parts = self.L_from(self.h, V1, self.e2sq)
            return L - self.L0, parts
        t = addr - N; r, b = divmod(t, self.B)
        u = self.U2[r, b]
        h = self.h - self.a[r, b] * (np.outer(unew, unew) - np.outer(u, u))
        e2 = self.e2sq + self.de2_move(r, b, unew)
        L, parts = self.L_from(h, self.V1, e2)
        return L - self.L0, parts

    def apply(self, words):
        """set new words (full recompute)."""
        self.words = words.copy()
        u = tree_u_batch(words, self.edges)
        u = u / np.linalg.norm(u, axis=1, keepdims=True)
        self.set_u(u[:N].copy(), u[N:].reshape(self.R, self.B, N).copy())


def allowed(wold, wnew):
    """move rules: same bit0 parity optional, bit5^bit6 kept, no multiples of 32 created/destroyed"""
    if wnew < 0 or wnew > 127:
        return False
    if (((wold >> 5) ^ (wold >> 6)) & 1) != (((wnew >> 5) ^ (wnew >> 6)) & 1):
        return False
    if (wold % 32 == 0) or (wnew % 32 == 0):
        return False
    return True


def eval_batch(S, addrs, newrows, chunk=1500):
    """vectorised exact dL for candidate (addr, new word row) pairs at the current state of S."""
    m = S.m
    out = np.empty(len(addrs))
    U = tree_u_batch(newrows, S.edges)
    U = U / np.linalg.norm(U, axis=1, keepdims=True)
    G1 = S.V1 @ S.V1.T
    for st in range(0, len(addrs), chunk):
        sl = slice(st, st + chunk)
        aa = addrs[sl]; uu = U[sl]
        n = len(aa)
        res = np.empty(n)
        one = aa < N
        for i in np.nonzero(one)[0]:
            V1 = S.V1.copy(); V1[aa[i]] = uu[i]
            res[i] = S.L_from(S.h, V1, S.e2sq)[0] - S.L0
        two = np.nonzero(~one)[0]
        if len(two):
            t = aa[two] - N; r = t // S.B; b = t % S.B
            un = uu[two]; uo = S.U2[r, b]
            Anew = un[:, IU[0]] * un[:, IU[1]] * SQ2
            dA = Anew - S.A[r, b]
            g = S.g[r, b]; w2 = S.wn2[r, b]
            RdA = dA @ S.R0
            t1 = 2 * (2 * (dA * S.R0g[r, b]).sum(1) + w2 * (dA * RdA).sum(1))
            dd = (dA * dA).sum(1); dg = (dA * g).sum(1); gg = (g * g).sum(1)
            nD = 2 * dd * gg + 2 * dg * dg + w2 * w2 * dd * dd + 4 * w2 * dd * dg
            e2 = S.e2sq + t1 + nD
            av = S.a[r, b]
            H = S.h[None] - av[:, None, None] * (un[:, :, None] * un[:, None, :] - uo[:, :, None] * uo[:, None, :])
            ev = np.linalg.eigvalsh(H)
            lr = ev[:, m.pair]
            # e1sq = ||V1^T diag(l) V1 - H||^2
            Qn2 = np.einsum('ni,ij,nj->n', lr, G1 ** 2, lr)
            QH = np.einsum('ni,nii->n', lr, np.einsum('ip,npq,jq->nij', S.V1, H, S.V1, optimize=True))
            Hn2 = (H * H).sum((1, 2))
            e1 = Qn2 - 2 * QH + Hn2
            Lam = np.abs(ev).sum(1) + S.wconst
            Esos = S.econst - (np.abs(ev).sum(1) - ev.sum(1))
            gap = m.Eu - Esos
            leff = np.sqrt(gap * (2 * Lam - gap))
            y = S.y
            res[two] = leff + y[0] * e1 / T1 ** 2 + y[1] * e2 / T2 ** 2 - y[2] * gap - S.L0
        out[sl] = res
    return out
