"""GROW-THEN-PRUNE global search for the DF-THC two-body factorization (FeMoCo, N=76).

Start from a model with MORE capacity than the target (more vectors per group and/or more groups),
optimize it, then shrink gradually to the target (R,B,C), re-optimizing after every shrink step.

Model is kept "ragged": a list of groups, group r = (U_r (B_r,N) unit vectors, W_r (B_r,C_r) weights).
  approximation = sum_r F_r F_r^T,  F_r = a(U_r)^T W_r   (P x C_r),  a(u) = packed vec(u u^T)

Shrink operators (all exact / closed form, see functions below):
  * prune_vectors : Optimal-Brain-Surgeon removal in the Gram metric G = (U U^T)^2 (= a(u).a(v)).
                    Removing vector b with the best least-squares re-fit of F_r on the remaining vectors
                    costs  |w_b|^2 / (G^-1)_bb  and transfers weight  W -= G^-1[:,b] w_b^T / (G^-1)_bb.
                    This one score covers both "small weight mass" and "redundant / near-duplicate".
  * truncate_cols : best rank-C' approximation of F_r (eigen-decomposition of W^T G W).
  * merge_groups  : pool two groups (block-diagonal weights) -- LOSSLESS; the pooled group is then pruned.
  * weight sweeps : exact per-group rank-C_r PSD weight solve against the full residual.

Usage examples (see --help):
  python grow_prune.py --target 8,143,44 --start 8,214,44 --grow-seconds 600 --stages 8 \
         --stage-seconds 120 --final-seconds 600 --out runs/gp8 --device cuda
  python grow_prune.py --target 5,143,90 --init some_8_143_44.npz ...   (merge 8 -> 5 groups, then prune)
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np
import torch

torch.set_default_dtype(torch.float64)
import lib
from lib import N, iu, sqrt2

T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:7.0f}s]', *a, flush=True)


# ----------------------------------------------------------------------------- model helpers (numpy)
def unit(U):
    return U / np.linalg.norm(U, axis=-1, keepdims=True)


def gF(U, W):
    return lib.amat(unit(U)).T @ W  # P x C


def allF(groups):
    return np.concatenate([gF(U, W) for U, W in groups], axis=1)


def exact_err(groups, Ms):
    return 1e3 * lib.err(allF(groups), Ms)


def shape_str(groups):
    Bs = [g[0].shape[0] for g in groups]; Cs = [g[1].shape[1] for g in groups]
    if len(set(Bs)) == 1 and len(set(Cs)) == 1:
        return f'({len(groups)},{Bs[0]},{Cs[0]})'
    return f'R={len(groups)} B={Bs} C={Cs}'


def save(path, groups, **meta):
    d = {}
    Bs = {g[0].shape[0] for g in groups}; Cs = {g[1].shape[1] for g in groups}
    if len(Bs) == 1 and len(Cs) == 1:
        d['U'] = np.stack([unit(g[0]) for g in groups]); d['W'] = np.stack([g[1] for g in groups])
    for r, (U, W) in enumerate(groups):
        d[f'U_{r}'] = unit(U); d[f'W_{r}'] = W
    d['R'] = len(groups)
    np.savez(path, **d, **meta)


def load(path):
    d = np.load(path)
    if 'U' in d.files:
        return [(d['U'][r].astype(np.float64), d['W'][r].astype(np.float64)) for r in range(d['U'].shape[0])]
    return [(d[f'U_{r}'], d[f'W_{r}']) for r in range(int(d['R']))]


# ----------------------------------------------------------------------------- shrink operators
def gram(U, ridge=1e-10):
    Un = unit(U)
    return (Un @ Un.T) ** 2 + ridge * np.eye(len(U))


def prune_vectors(U, W, k, ridge=1e-10, refresh=16, mode='obs'):
    """Remove k vectors from one group by greedy OBS with weight transfer. Returns U,W,total_cost.
    mode='mass': plain smallest-|w_b|^2 deletion without weight transfer (ablation baseline)."""
    U = unit(U).copy(); W = W.copy(); tot = 0.0
    if mode == 'mass':
        m = (W ** 2).sum(1); keep = np.sort(np.argsort(m)[k:])
        return U[keep], W[keep], float(np.sort(m)[:k].sum())
    Gi = None
    for it in range(k):
        if Gi is None or it % refresh == 0:
            Gi = np.linalg.inv(gram(U, ridge))
        d = np.maximum(np.diag(Gi), 1e-300)
        if mode == 'obsw':   # loss-aware: dL ~ 2 tr(dF S dF^T), S = F^T F = W^T G W (column energies of the group)
            Un = U @ U.T; S = W.T @ ((Un * Un) @ W)
            cost = np.einsum('bc,cd,bd->b', W, S, W) / d
        else:
            cost = (W ** 2).sum(1) / d
        b = int(np.argmin(cost)); tot += float(cost[b])
        W = W - np.outer(Gi[:, b], W[b]) / Gi[b, b]
        Gi = Gi - np.outer(Gi[:, b], Gi[b]) / Gi[b, b]
        keep = np.arange(len(U)) != b
        U = U[keep]; W = W[keep]; Gi = Gi[np.ix_(keep, keep)]
    return U, W, tot


def truncate_cols(U, W, C):
    """Best rank-C approximation of F = a(U)^T W, expressed as a column rotation + truncation of W."""
    S = W.T @ gram(U, 0.0) @ W
    mu, Z = np.linalg.eigh(S)
    Z = Z[:, ::-1][:, :C]
    return W @ Z, float(np.maximum(mu[::-1][C:], 0).sum())


def pad_cols(W, C, rng, eps=1e-6):
    if W.shape[1] >= C:
        return W
    return np.concatenate([W, eps * rng.standard_normal((W.shape[0], C - W.shape[1]))], axis=1)


def merge_groups(g1, g2):
    (U1, W1), (U2, W2) = g1, g2
    W = np.zeros((len(U1) + len(U2), W1.shape[1] + W2.shape[1]))
    W[:len(U1), :W1.shape[1]] = W1; W[len(U1):, W1.shape[1]:] = W2
    return np.concatenate([unit(U1), unit(U2)]), W


def merge_to(groups, R, B, mode='greedy', rng=None):
    """Lossless merging down to R groups. greedy: pick the pair whose pooled set is cheapest to prune to B.
    random: random pair among the currently smallest groups (gives distinct 'seeds' for a fixed init)."""
    groups = list(groups)
    while len(groups) > R:
        best = None
        if mode == 'random':
            order = sorted(range(len(groups)), key=lambda k: (len(groups[k][0]), rng.random()))
            best = (float('nan'), min(order[:2]), max(order[:2]))
        for i in range(len(groups) if mode == 'greedy' else 0):
            for j in range(i + 1, len(groups)):
                U, W = merge_groups(groups[i], groups[j])
                c = prune_vectors(U, W, max(len(U) - B, 0), refresh=10 ** 9)[2] if len(U) > B else 0.0
                c = c + 1e-12 * len(U)  # tie-break: smaller pools first
                if best is None or c < best[0]:
                    best = (c, i, j)
        c, i, j = best
        log(f'merge groups {i}+{j} (pooled OBS prune cost {c:.3e})')
        m = merge_groups(groups[i], groups[j])
        groups = [g for k, g in enumerate(groups) if k not in (i, j)] + [m]
    return groups


def weight_sweeps(groups, Ms, sweeps=1):
    """Exact block-coordinate rank-C_r PSD weight solves on the full target. Monotone in the exact error."""
    groups = [(unit(U), W.copy()) for U, W in groups]
    Fs = [gF(U, W) for U, W in groups]
    E = Ms - sum(F @ F.T for F in Fs)
    for s in range(sweeps):
        for r, (U, W) in enumerate(groups):
            E += Fs[r] @ Fs[r].T
            Q, S, Vt = np.linalg.svd(lib.amat(U).T, full_matrices=False)  # P x B
            keep = S > 1e-7 * S[0]
            Q, S, Vt = Q[:, keep], S[keep], Vt[keep]
            T = Q.T @ E @ Q
            mu, Z = np.linalg.eigh(T); C = W.shape[1]
            mu = np.maximum(mu[::-1][:C], 0); Z = Z[:, ::-1][:, :C]
            Wn = Vt.T @ ((Z * np.sqrt(mu)) / S[:, None])
            if Wn.shape[1] < C:
                Wn = np.concatenate([Wn, np.zeros((Wn.shape[0], C - Wn.shape[1]))], 1)
            groups[r] = (U, Wn); Fs[r] = gF(U, Wn); E -= Fs[r] @ Fs[r].T
    return groups, 1e3 * float(np.linalg.norm(E))


# ----------------------------------------------------------------------------- L-BFGS (torch, any device)
class Refiner:
    """L-BFGS on the top-KT eigen target M_K = VL^T VL.
    form 'gram'  : |F^T F|^2 - 2|VL F|^2 + c0   (cheap: O(P K^2); needs fp64 -- catastrophic cancellation in fp32)
    form 'direct': |M_K - F F^T|^2              (O(P^2 K); numerically safe in fp32)
    """
    def __init__(self, Ms, ev, V, dev, KT=800):
        self.dev = dev
        self.VL64 = torch.tensor((V[:, :KT] * np.sqrt(np.maximum(ev[:KT], 0))).T.copy(), device=dev)
        self.c0 = float(np.sum(ev[:KT] ** 2))
        self.i0 = torch.tensor(iu[0], device=dev); self.i1 = torch.tensor(iu[1], device=dev)
        self.s2_64 = torch.tensor(sqrt2, device=dev)
        self.evals = 0; self.cache = {}

    def consts(self, dt, form):
        key = (dt, form)
        if key not in self.cache:
            self.cache.clear()
            VL = self.VL64.to(dt)
            self.cache[key] = (VL if form == 'gram' else None, (self.VL64.T @ self.VL64).to(dt) if form == 'direct' else None,
                               self.s2_64.to(dt))
        return self.cache[key]

    def loss(self, Us, Ws, dt=torch.float64, form='gram'):
        VL, MK, s2 = self.consts(dt, form)
        Fs = []
        for Ut, Wt in zip(Us, Ws):
            Un = Ut / Ut.norm(dim=-1, keepdim=True)
            A = Un[:, self.i0] * Un[:, self.i1] * s2  # B x P
            Fs.append(A.T @ Wt)
        F = torch.cat(Fs, 1)
        if form == 'direct':
            E = MK - F @ F.T
            return (E * E).sum()
        G = F.T @ F; H = VL @ F
        return (G * G).sum() - 2 * (H * H).sum() + self.c0

    def run(self, groups, seconds, tag='', max_evals=None, print_every=60.0, dtype='fp64', form=None, rtol=0.0):
        if seconds <= 0:
            return groups
        dt = torch.float32 if dtype == 'fp32' else torch.float64
        form = form or ('direct' if dtype == 'fp32' else 'gram')
        Us = [torch.tensor(unit(U), device=self.dev, dtype=dt, requires_grad=True) for U, _ in groups]
        Ws = [torch.tensor(W, device=self.dev, dtype=dt, requires_grad=True) for _, W in groups]
        o = torch.optim.LBFGS(Us + Ws, lr=1, max_iter=50, history_size=100, line_search_fn='strong_wolfe',
                              tolerance_grad=1e-14, tolerance_change=1e-16)
        t = time.time(); n = [0]; lastp = t; stall = 0; prev = None
        while time.time() - t < seconds and (max_evals is None or n[0] < max_evals):
            def closure():
                o.zero_grad(); l = self.loss(Us, Ws, dt, form); l.backward(); n[0] += 1; return l
            l = float(o.step(closure).detach())
            if not np.isfinite(l):
                log(f'  {tag} non-finite loss, stopping stage'); break
            if time.time() - lastp > print_every:
                log(f'  {tag} [{dtype}/{form}] evals={n[0]} ({n[0] / (time.time() - t):.1f}/s) err~{1e3 * np.sqrt(max(l, 0)):.3f}')
                lastp = time.time()
            stall = stall + 1 if (prev is not None and prev - l <= 1e-15 * max(abs(l), 1e-30)) else 0
            slow = prev is not None and rtol > 0 and (prev - l) < rtol * abs(l)   # <rtol relative loss drop per 50 its
            prev = l
            if stall >= 3 or slow:
                break
        self.evals += n[0]
        if self.dev != 'cpu' and torch.cuda.is_available():
            torch.cuda.synchronize()
        log(f'  {tag} [{dtype}/{form}] done: {n[0]} evals in {time.time() - t:.0f}s = {n[0] / max(time.time() - t, 1e-9):.2f} evals/s')
        return [(unit(U.detach().cpu().numpy().astype(np.float64)), W.detach().cpu().numpy().astype(np.float64))
                for U, W in zip(Us, Ws)]


def bench(ref, groups, n=20):
    """Measured evals/s (loss + gradient) for each precision / loss form on the current model."""
    res = {}
    for dtype, form in (('fp64', 'gram'), ('fp64', 'direct'), ('fp32', 'direct'), ('fp32', 'gram')):
        dt = torch.float32 if dtype == 'fp32' else torch.float64
        Us = [torch.tensor(unit(U), device=ref.dev, dtype=dt, requires_grad=True) for U, _ in groups]
        Ws = [torch.tensor(W, device=ref.dev, dtype=dt, requires_grad=True) for _, W in groups]
        for i in range(n + 2):
            if i == 2:
                if torch.cuda.is_available() and ref.dev != 'cpu': torch.cuda.synchronize()
                t = time.time()
            l = ref.loss(Us, Ws, dt, form); torch.autograd.grad(l, Us + Ws)
        if torch.cuda.is_available() and ref.dev != 'cpu': torch.cuda.synchronize()
        res[f'{dtype}/{form}'] = n / (time.time() - t)
        log(f'BENCH {shape_str(groups)} {dtype}/{form}: {res[f"{dtype}/{form}"]:.2f} evals/s, loss->err {1e3 * max(float(l.detach()), 0) ** 0.5:.4f} mHa')
    log(f'BENCH ratio fp32/direct : fp64/gram = {res["fp32/direct"] / res["fp64/gram"]:.2f}x')


# ----------------------------------------------------------------------------- init
def init_groups(a, Ms, rng):
    R, B, C = a.target
    if a.init:
        if a.init == 'public':
            U, W = lib.load_public(); groups = [(U[r], W[r]) for r in range(len(U))]
        else:
            groups = load(a.init)
        log(f'loaded init {a.init}: {shape_str(groups)} err {exact_err(groups, Ms):.3f} mHa')
        if a.start:  # grow an existing solution: add fresh localized vectors with ~zero weight
            import opt
            R0, B0, C0 = a.start
            assert R0 == len(groups), 'with --init, --start may only grow B and C'
            Ux, _ = opt.sparse_init(R0, max(B0, N + 1), 1, seed=a.seed)
            new = []
            for r, (U, W) in enumerate(groups):
                k = B0 - len(U)
                if k > 0:
                    U = np.concatenate([unit(U), unit(Ux[r, -k:])]); W = np.concatenate([W, np.zeros((k, W.shape[1]))])
                new.append((U, pad_cols(W, C0, rng)))
            groups = new
        return groups, False
    import opt
    R0, B0, C0 = a.start or a.target
    U, W = opt.sparse_init(R0, B0, C0, seed=a.seed)
    return [(U[r], W[r]) for r in range(R0)], True


# ----------------------------------------------------------------------------- main schedule
def main():
    tri = lambda s: tuple(int(x) for x in s.split(','))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--target', type=tri, required=True, help='R,B,C of the final model')
    ap.add_argument('--start', type=tri, default=None, help='R0,B0,C0 of the grown model (default: target)')
    ap.add_argument('--init', default=None, help="npz with U,W (or a stage file of this script), or 'public'")
    ap.add_argument('--grow-seconds', type=float, default=600, help='L-BFGS time on the grown model')
    ap.add_argument('--stages', type=int, default=8, help='number of shrink stages')
    ap.add_argument('--stage-seconds', type=float, default=120, help='L-BFGS time after each shrink stage')
    ap.add_argument('--final-seconds', type=float, default=600, help='L-BFGS time at the target shape')
    ap.add_argument('--schedule', default='linear', choices=['linear', 'geometric'],
                    help='linear: equal vector counts per stage; geometric: equal fraction of the excess')
    ap.add_argument('--sweeps', type=int, default=1, help='exact weight sweeps after each shrink (0 = off)')
    ap.add_argument('--prune', default='obsw', choices=['obs', 'obsw', 'mass'],
                    help='obs: Gram-metric Optimal-Brain-Surgeon removal with weight transfer; obsw: same, saliency weighted '
                         'by the group column energies F^T F (second-order loss estimate); mass: smallest weight mass')
    ap.add_argument('--merge', default='greedy', choices=['greedy', 'random'],
                    help='how to choose group pairs when the start has more groups than the target (random uses --seed)')
    ap.add_argument('--dtype', default='fp64', choices=['fp64', 'fp32'],
                    help='precision of the bulk L-BFGS (grow + shrink stages + final). fp32 uses the direct residual loss')
    ap.add_argument('--fp64-frac', type=float, default=0.25,
                    help='with --dtype fp32: fraction of every grow/stage/final time budget spent in fp64 at its end')
    ap.add_argument('--stage-rtol', type=float, default=0.0,
                    help='end a shrink stage early when the loss drops by less than this fraction per 50 L-BFGS iterations; '
                         'the unused stage time is banked for later stages and the final stage (0 = fixed stage times)')
    ap.add_argument('--bench', action='store_true', help='print evals/s for fp64 vs fp32 on the start model, then continue')
    ap.add_argument('--polish-seconds', type=float, default=0, help='extra fp64 L-BFGS at the target shape, at the very end')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    Ms, ev, V = lib.load_M()
    ref = Refiner(Ms, ev, V, a.device)
    R, B, C = a.target
    hist = []

    bank = [0.0]   # stage time saved by early convergence (--stage-rtol) is carried over to later stages

    def opt_run(groups, seconds, tag, rtol=0.0):
        t = time.time(); budget = seconds + (bank[0] if rtol > 0 else 0.0)
        if a.dtype == 'fp32' and budget > 0:
            groups = ref.run(groups, budget * (1 - a.fp64_frac), tag, dtype='fp32', rtol=rtol)
            groups = ref.run(groups, budget - (time.time() - t), tag, dtype='fp64', rtol=rtol)
        else:
            groups = ref.run(groups, budget, tag, rtol=rtol)
        if rtol > 0:
            bank[0] = max(budget - (time.time() - t), 0.0)
        return groups

    def record(stage, groups):
        e = exact_err(groups, Ms)
        hist.append({'stage': stage, 'shape': shape_str(groups), 'error_mHa': e, 'evals': ref.evals,
                     'elapsed_s': time.time() - T0})
        save(out / f'stage_{stage}.npz', groups)
        (out / 'history.json').write_text(json.dumps(hist, indent=1))
        log(f'STAGE {stage} shape {shape_str(groups)} exact err {e:.3f} mHa  (total evals {ref.evals})')
        return e

    groups, fresh = init_groups(a, Ms, rng)
    if fresh:
        groups, e = weight_sweeps(groups, Ms, 3)
        log(f'seed {shape_str(groups)} after weight sweeps: {e:.3f} mHa')
    # --- lossless group merging, free column padding
    if len(groups) > R:
        groups = merge_to(groups, R, B, a.merge, rng)
    assert len(groups) == R, f'cannot grow the number of groups ({len(groups)} -> {R})'
    if any(g[1].shape[1] < C for g in groups):
        groups = [(U, pad_cols(W, C, rng)) for U, W in groups]
        groups, e = weight_sweeps(groups, Ms, max(a.sweeps, 1))
        log(f'padded columns to >= {C}: {e:.3f} mHa')
    assert all(len(g[0]) >= B for g in groups), 'every group needs at least the target number of vectors'
    record('grow_start', groups)
    if a.bench:
        bench(ref, groups)
    groups = opt_run(groups, a.grow_seconds, 'grow')
    record('grown', groups)

    # --- gradual shrink
    S = a.stages if any(len(g[0]) > B or g[1].shape[1] > C for g in groups) else 0
    for s in range(S):
        left = S - s
        new = []; tot = 0.0
        for U, W in groups:
            xb = len(U) - B; xc = W.shape[1] - C
            frac = 1.0 / left if a.schedule == 'linear' else (1.0 if left == 1 else 1 - 0.5 ** (1.0 / max(S / 4, 1)))
            kb = xb if left == 1 else min(xb, int(np.ceil(xb * frac)))
            kc = xc if left == 1 else min(xc, int(np.ceil(xc * frac)))
            if kc > 0:
                W, c = truncate_cols(U, W, W.shape[1] - kc); tot += c
            if kb > 0:
                U, W, c = prune_vectors(U, W, kb, mode=a.prune); tot += c
            new.append((U, W))
        groups = new
        e0 = exact_err(groups, Ms)
        if a.sweeps:
            groups, e1 = weight_sweeps(groups, Ms, a.sweeps)
        else:
            e1 = e0
        log(f'shrink {s + 1}/{S} -> {shape_str(groups)}: after prune {e0:.3f}, after sweeps {e1:.3f} mHa')
        last = s == S - 1
        groups = opt_run(groups, a.final_seconds + bank[0] if last else a.stage_seconds, f'stage{s + 1}', 0.0 if last else a.stage_rtol)
        record('final' if last else f'shrink{s + 1}', groups)
    if S == 0:
        groups = opt_run(groups, a.final_seconds, 'final')
        record('final', groups)
    if a.polish_seconds > 0:
        groups = ref.run(groups, a.polish_seconds, 'polish', dtype='fp64')
        record('polish', groups)
    U = np.stack([g[0] for g in groups]); W = np.stack([g[1] for g in groups])
    e = 1e3 * lib.err(lib.factors(U, W), Ms)
    np.savez(out / f'final_{R}_{B}_{C}.npz', U=U, W=W)
    log(f'FINAL {U.shape[:2] + W.shape[2:]} exact err {e:.3f} mHa, evals {ref.evals}, saved {out}/final_{R}_{B}_{C}.npz')
    for h in hist:
        print('HIST', json.dumps(h), flush=True)


if __name__ == '__main__':
    main()
