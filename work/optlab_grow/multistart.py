"""GPU multi-start of the localized-seed L-BFGS optimizer (advisor design), with optional near-duplicate motif seeding.

For each seed: localized Hamiltonian-built seed (opt.sparse_init) [+ motif: a fraction of vectors replaced by
perturbed twins of other vectors in the same group, mimicking the near-duplicate pairs of the deep public basin]
-> 3 exact block weight sweeps -> full-batch float64 L-BFGS on GPU (packed pair space, top-800 eigen target)
for a fixed time budget -> exact error on the full packed M. Keeps every result; prints a ranking.

Usage: python multistart.py R B C SEEDS SECONDS_PER_SEED OUTDIR [--motif 0.0,0.15] [--device cuda]
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np
import torch
import opt
from lib import err, factors

torch.set_default_dtype(torch.float64)


def motif(U, frac, rng, jitter=0.15):
    """Replace a fraction of each group's vectors by perturbed twins of other vectors in the same group."""
    R, B, N = U.shape
    U = U.copy()
    k = int(round(frac * B))
    for r in range(R):
        dst = rng.choice(B, size=k, replace=False)
        src = rng.choice(np.setdiff1d(np.arange(B), dst), size=k, replace=True)
        base = U[r, src] / np.linalg.norm(U[r, src], axis=1, keepdims=True)
        U[r, dst] = base + jitter * rng.standard_normal((k, N)) * np.abs(base).max(axis=1, keepdims=True)
    return U


def refine_dev(U, W, seconds, dev, tag):
    VL = opt.VL.to(dev); i0 = opt.i0.to(dev); i1 = opt.i1.to(dev); s2 = opt.s2.to(dev); c0 = opt.c0
    Ut = torch.tensor(U, device=dev, requires_grad=True); Wt = torch.tensor(W, device=dev, requires_grad=True)

    def loss():
        Un = Ut / Ut.norm(dim=-1, keepdim=True)
        A = Un[..., i0] * Un[..., i1] * s2
        F = torch.einsum('rbp,rbc->prc', A, Wt).reshape(A.shape[-1], -1)
        G = F.T @ F; H = VL @ F
        return (G * G).sum() - 2 * (H * H).sum() + c0

    o = torch.optim.LBFGS([Ut, Wt], lr=1, max_iter=50, history_size=100, line_search_fn='strong_wolfe',
                          tolerance_grad=1e-14, tolerance_change=1e-16)
    t = time.time(); n = [0]; last = None
    while time.time() - t < seconds:
        def closure():
            o.zero_grad(); l = loss(); l.backward(); n[0] += 1; return l
        l = o.step(closure)
        e = 1e3 * float(np.sqrt(max(l.item(), 0)))
        if last is None or n[0] - last >= 2000:
            print(f'  {tag} t={time.time() - t:.0f}s evals={n[0]} err~{e:.3f}', flush=True); last = n[0]
    return Ut.detach().cpu().numpy(), Wt.detach().cpu().numpy(), n[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('R', type=int); ap.add_argument('B', type=int); ap.add_argument('C', type=int)
    ap.add_argument('seeds', type=int); ap.add_argument('seconds', type=float); ap.add_argument('outdir')
    ap.add_argument('--motif', default='0.0')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    results = []
    for frac in [float(x) for x in a.motif.split(',')]:
        for s in range(a.seeds):
            rng = np.random.default_rng(1000 + s)
            U, W = opt.sparse_init(a.R, a.B, a.C, seed=s)
            if frac > 0:
                U = motif(U, frac, rng)
            W = opt.fitQ_sweeps(U, W, 3)
            tag = f'({a.R},{a.B},{a.C}) motif{frac} seed{s}'
            U, W, n = refine_dev(U, W, a.seconds, a.device, tag)
            e = 1e3 * err(factors(U, W), opt.Ms)
            results.append({'shape': [a.R, a.B, a.C], 'motif': frac, 'seed': s, 'evals': n, 'error_mHa': e})
            np.savez(out / f'ms_{a.R}_{a.B}_{a.C}_m{frac}_s{s}.npz', U=U, W=W)
            print('RESULT', json.dumps(results[-1]), flush=True)
            (out / f'results_{a.R}_{a.B}_{a.C}.json').write_text(json.dumps(results, indent=1))
    for r in sorted(results, key=lambda r: r['error_mHa']):
        print('RANK', json.dumps(r), flush=True)


if __name__ == '__main__':
    main()
