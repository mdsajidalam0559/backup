"""Code-preserving discrete polish of a rounded two-body word table, with exact error_2^2 pricing.

Idea after Syed Asad Ali's word_greedy / code_improve (Apache-2.0, external/src/dfthcsos_syed/.../research/scripts);
re-implemented here (no code copied). Moves (all keep codes T, C1, C2, C3):
  * coded batches (3..14): pairs (+d on word j, -d on word j') of one row, d in {2, 4} (keeps bit 0 and the
    bit-1 parity; the bit-2 parity is checked), and single +-8 (keeps bits 0..2);
  * uncoded batches (0..2): single +-1, +-2;
  every move must keep bit7^bit6 (code T).
Exact price of changing row b (group r, weights w_b) by delta_a (packed vec of u'u'^T - u u^T):
  F' = F + delta_a wv^T,  dE2 = 2<G,D> + |D|^2 - 2(2 q.y + (delta_a.q)|wv|^2),  D = s wv^T + wv s^T + n wv wv^T,
  s = F^T delta_a, q = M delta_a, y = F wv, n = |delta_a|^2.
Greedy rounds: price, apply the best improving move per row (at most --max-apply), recompute exactly
(shrink max-apply on overshoot), periodic w-only L-BFGS.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

import rlib
from rlib import N, NA, IU, SQ2, P


def amat(U):
    return U[:, IU[0]] * U[:, IU[1]] * SQ2


class State:
    def __init__(self, ctx, words, w):
        self.ctx = ctx; self.edges = ctx.edges
        self.M = ctx.Ms; self.MM = ctx.MM
        self.words = words.copy(); self.w = w.copy()
        self.R, self.B, self.C = w.shape
        self.refresh()

    def refresh(self):
        R, B, C = self.R, self.B, self.C
        self.U = rlib.decode_np(self.words / 128.0, self.edges)
        self.A = amat(self.U)                                     # (V,P)
        self.F = np.einsum('rbp,rbc->prc', self.A.reshape(R, B, P), self.w).reshape(P, R * C)
        self.G = self.F.T @ self.F
        self.MF = self.M @ self.F
        self.E2 = float(np.sum(self.G ** 2) - 2 * np.sum(self.F * self.MF) + self.MM)
        # per-row y = F wv (wv = w_b in its group's columns) and wv-dependent scalars
        Fr = self.F.reshape(P, R, C)
        self.Y = np.einsum('prc,rbc->rbp', Fr, self.w).reshape(R * B, P)
        Gr = self.G.reshape(R, C, R, C)
        self.GW = np.einsum('rcsd,sbd->sbrc', Gr, self.w).reshape(R * B, R * C)  # row b: G wv  (RC)
        self.wn2 = (self.w ** 2).sum(2).reshape(-1)

    def err(self):
        return math.sqrt(max(self.E2, 0.0))

    def price(self, rows, new_words):
        """rows (n,), new_words (n,75) -> dE2 (n,)."""
        R, B, C = self.R, self.B, self.C
        Un = rlib.decode_np(new_words / 128.0, self.edges)
        dA = amat(Un) - self.A[rows]
        s = dA @ self.F                                           # (n,RC)
        q = dA @ self.M                                           # (n,P)
        y = self.Y[rows]
        n = (dA * dA).sum(1)
        wn2 = self.wn2[rows]
        g = rows // B
        wv_dot = lambda X: np.einsum('nc,nc->n', X.reshape(len(rows), R, C)[np.arange(len(rows)), g], self.w.reshape(R * B, C)[rows])
        GWr = self.GW[rows]
        sGw = (s * GWr).sum(1)
        wGw = wv_dot(GWr)
        sw = (dA * y).sum(1)
        ss = (s * s).sum(1)
        GD = 2 * sGw + n * wGw
        DD = 2 * ss * wn2 + 2 * sw ** 2 + n ** 2 * wn2 ** 2 + 4 * n * sw * wn2
        lin = 2 * (q * y).sum(1) + (dA * q).sum(1) * wn2
        return 2 * GD + DD - 2 * lin


def helper_ok(old, new):
    return (((old >> 7) ^ (old >> 6)) & 1) == (((new >> 7) ^ (new >> 6)) & 1)


def gen_moves(words, sens_rows_cols):
    """Candidate (row, col_a, d_a, col_b, d_b) moves; col_b = -1 for singles."""
    moves = []
    rows_sens, cols_sens = sens_rows_cols
    for r, t in zip(rows_sens, cols_sens):
        k = t // 5
        if k <= 2:
            for d in (-2, -1, 1, 2):
                moves.append((r, t, d, -1, 0))
        else:
            for d in (-8, 8):
                moves.append((r, t, d, -1, 0))
            for t2 in range(5 * k, 5 * k + 5):
                if t2 == t:
                    continue
                for d in (-4, -2, 2, 4):
                    moves.append((r, t, d, t2, -d))
    mv = np.array(moves, dtype=np.int64)
    old_a = words[mv[:, 0], mv[:, 1]]; new_a = (old_a + mv[:, 2]) % 256
    ok = helper_ok(old_a, new_a)
    pair = mv[:, 3] >= 0
    old_b = np.where(pair, words[mv[:, 0], np.maximum(mv[:, 3], 0)], 0); new_b = (old_b + mv[:, 4]) % 256
    ok &= ~pair | helper_ok(old_b, new_b)
    # bit-2 parity unchanged for pairs
    ok &= ~pair | ((((old_a ^ new_a) ^ (old_b ^ new_b)) >> 2) & 1) == 0
    # bit-1 parity: +-2 flips bit 1 of both (ok); +-4 keeps bit 1 (ok); bit 0 unchanged (even d)
    return mv[ok]


def apply_moves(words, mv):
    w2 = words.copy()
    w2[mv[:, 0], mv[:, 1]] = (w2[mv[:, 0], mv[:, 1]] + mv[:, 2]) % 256
    p = mv[:, 3] >= 0
    w2[mv[p, 0], mv[p, 3]] = (w2[mv[p, 0], mv[p, 3]] + mv[p, 4]) % 256
    return w2


def refit_w(ctx, words, w, iters):
    R, B, C = w.shape
    model = rlib.TorchModel(ctx, R, B, C)
    th = words / 128.0
    _, w2, e, _ = rlib.lbfgs(model, th, th, np.zeros(th.shape, bool), w, iters, opt_th=False)
    return w2, e


def polish(ctx, words, w, rounds=20, top_frac=0.15, max_apply=300, w_every=3, w_iters=60, seconds=1800, log=print):
    st = State(ctx, words, w)
    t0 = time.time()
    log(f'  polish start {st.err()*1e3:.4f} mHa')
    import gptq
    for it in range(rounds):
        if time.time() - t0 > seconds:
            break
        H = gptq.row_hessians(st.words / 128.0, st.w, ctx.edges)
        hd = np.diagonal(H, axis1=1, axis2=2)
        thr = np.quantile(hd, 1 - top_frac)
        rs, cs = np.nonzero(hd >= thr)
        mv = gen_moves(st.words, (rs, cs))
        dE = np.empty(len(mv))
        for i0 in range(0, len(mv), 1500):
            sl = mv[i0:i0 + 1500]
            nw = st.words[sl[:, 0]].copy()
            nw[np.arange(len(sl)), sl[:, 1]] = (nw[np.arange(len(sl)), sl[:, 1]] + sl[:, 2]) % 256
            p = sl[:, 3] >= 0
            idx = np.nonzero(p)[0]
            nw[idx, sl[idx, 3]] = (nw[idx, sl[idx, 3]] + sl[idx, 4]) % 256
            dE[i0:i0 + 1500] = st.price(sl[:, 0], nw)
        order = np.argsort(dE)
        chosen, used = [], set()
        for i in order:
            if dE[i] >= 0 or len(chosen) >= max_apply:
                break
            r = int(mv[i, 0])
            if r in used:
                continue
            used.add(r); chosen.append(i)
        if not chosen:
            log('  no improving move'); break
        before = st.E2
        old = st.words.copy()
        st.words = apply_moves(st.words, mv[chosen])
        st.refresh()
        if st.E2 > before:
            st.words = old; st.refresh(); max_apply = max(10, max_apply // 3)
            log(f'  round {it}: overshoot, max_apply -> {max_apply}')
            continue
        log(f'  round {it}: {len(mv)} moves priced, applied {len(chosen)} (pred {dE[chosen].sum():.3e}, '
            f'actual {st.E2-before:.3e}) -> {st.err()*1e3:.4f} mHa ({time.time()-t0:.0f} s)')
        if (it + 1) % w_every == 0:
            st.w, e = refit_w(ctx, st.words, st.w, w_iters); st.refresh()
            log(f'  w refit -> {st.err()*1e3:.4f} mHa')
    st.w, e = refit_w(ctx, st.words, st.w, w_iters * 3); st.refresh()
    log(f'  polish end {st.err()*1e3:.4f} mHa')
    return st.words, st.w, st.err()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('two_body'); ap.add_argument('out')
    ap.add_argument('--rounds', type=int, default=30)
    ap.add_argument('--seconds', type=int, default=1800)
    a = ap.parse_args()
    torch.set_num_threads(6)
    ctx = rlib.Ctx(need_ref=False)
    z = np.load(a.two_body)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / 'polish_log.txt', 'a')

    def log(s):
        print(s, flush=True); logf.write(s + '\n'); logf.flush()
    words, w, e = polish(ctx, z['words2'].astype(np.int64), z['w'], rounds=a.rounds, seconds=a.seconds, log=log)
    np.savez(out / 'two_body.npz', words2=words, w=w, R=w.shape[0], B=w.shape[1], C=w.shape[2], error_2=e,
             cont_error_2=z['cont_error_2'])


if __name__ == '__main__':
    main()
