"""Split each group of a (R,B,C) parent into k subgroups (lossless except cross-terms), then exact rank-C' weight
sweeps and optional L-BFGS.  New shape (k*R, B', C').  Partition: balanced spectral k-way cut of the affinity
A_bb' = (W W^T)_bb'^2 * ((u_b.u_b')^2 + eps) followed by greedy swap refinement (cut weight)."""
import argparse, time, json, os
import numpy as np, torch
torch.set_default_dtype(torch.float64)
import lib, grow_prune as gp

def affinity(U, W, mode):
    G = W @ W.T
    Un = gp.unit(U); O = (Un @ Un.T) ** 2
    if mode == 'g2': A = G ** 2
    elif mode == 'g2o': A = G ** 2 * (O + 0.05)
    elif mode == 'go': A = np.abs(G) * O
    np.fill_diagonal(A, 0); return A

def bisect(A, sizes, rng, swaps=4000):
    n = len(A)
    if len(sizes) == 1: return [np.arange(n)]
    L = np.diag(A.sum(1)) - A
    mu, V = np.linalg.eigh(L + 1e-12 * np.eye(n))
    f = V[:, 1]; order = np.argsort(f)
    s0 = sizes[0] if len(sizes) == 2 else sum(sizes[:len(sizes)//2])
    lab = np.zeros(n, int); lab[order[s0:]] = 1
    # greedy pair swaps reducing the cut
    for it in range(swaps):
        ext = np.array([A[i, lab != lab[i]].sum() - A[i, (lab == lab[i])].sum() for i in range(n)])
        i0 = np.where(lab == 0)[0]; i1 = np.where(lab == 1)[0]
        a = i0[np.argmax(ext[i0])]; b = i1[np.argmax(ext[i1])]
        gain = ext[a] + ext[b] - 2 * A[a, b]
        if gain <= 1e-15: break
        lab[a], lab[b] = 1, 0
    parts = []
    for side, sub in ((0, sizes[:len(sizes)//2] if len(sizes) > 2 else sizes[:1]), (1, sizes[len(sizes)//2:] if len(sizes) > 2 else sizes[1:])):
        idx = np.where(lab == side)[0]
        for p in bisect(A[np.ix_(idx, idx)], list(sub), rng, swaps):
            parts.append(idx[p])
    return parts

def main():
    tri = lambda s: tuple(int(x) for x in s.split(','))
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', required=True)
    ap.add_argument('--k', type=int, default=2)
    ap.add_argument('--B', type=int, required=True, help='target vectors per new group (pad with dummies / OBS-prune)')
    ap.add_argument('--C', type=int, required=True)
    ap.add_argument('--aff', default='g2o')
    ap.add_argument('--random', action='store_true', help='control: random balanced partition')
    ap.add_argument('--sweeps', type=int, default=4)
    ap.add_argument('--seconds', type=float, default=0)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--dtype', default='fp64')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--fp64-frac', type=float, default=0.25, help='with --dtype fp32: last fraction of time in fp64')
    ap.add_argument('--resume', default=None, help='npz of an already split model: skip the split, just refine')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '3')))
    rng = np.random.default_rng(a.seed)
    Ms, ev, V = lib.load_M()
    groups = gp.load(a.init)
    gp.log(f'parent {gp.shape_str(groups)} err {gp.exact_err(groups, Ms):.3f} mHa')
    new = []
    for U, W in ([] if a.resume else groups):
        n = len(U); base = n // a.k; sizes = [base + (1 if i < n % a.k else 0) for i in range(a.k)]
        if a.random:
            perm = rng.permutation(n); parts = np.split(perm, np.cumsum(sizes)[:-1])
        else:
            parts = bisect(affinity(U, W, a.aff), sizes, rng)
        for p in parts:
            Up, Wp = gp.unit(U[p]), W[p]
            if len(Up) > a.B:
                Up, Wp, _ = gp.prune_vectors(Up, Wp, len(Up) - a.B, mode='obsw')
            if len(Up) < a.B:   # dummy vectors: perturbed copies of the strongest vectors, zero weight
                k = a.B - len(Up); s = np.argsort(-(Wp ** 2).sum(1))[:k]
                Up = np.concatenate([Up, gp.unit(Up[s] + 0.05 * rng.standard_normal((k, Up.shape[1])))])
                Wp = np.concatenate([Wp, np.zeros((k, Wp.shape[1]))])
            new.append((Up, Wp))
    if a.resume:
        new = gp.load(a.resume)
    e0 = gp.exact_err([(U, W) for U, W in new], Ms)
    gp.log(f'after split (cross-terms dropped, C unchanged per piece): {e0:.3f} mHa')
    new = [(U, gp.pad_cols(W, a.C, rng)) if W.shape[1] < a.C else (U, gp.truncate_cols(U, W, a.C)[0]) for U, W in new]
    hist = []
    for s in range(a.sweeps):
        new, e = gp.weight_sweeps(new, Ms, 1)
        gp.log(f'sweep {s+1}: {gp.shape_str(new)} {e:.3f} mHa'); hist.append(('sweep', s + 1, e))
    os.makedirs(a.out, exist_ok=True)
    gp.save(f'{a.out}/split.npz', new)
    if a.seconds > 0:
        ref = gp.Refiner(Ms, ev, V, a.device)
        t = time.time(); chunk = max(60.0, a.seconds / 10)
        while time.time() - t < a.seconds:
            el = time.time() - t
            dt = 'fp64' if (a.dtype == 'fp64' or el > (1 - a.fp64_frac) * a.seconds) else 'fp32'
            new = ref.run(new, min(chunk, a.seconds - el), 'refine', dtype=dt, print_every=1e9)
            e = gp.exact_err(new, Ms); hist.append(('refine', ref.evals, e))
            gp.log(f'REFINE evals {ref.evals} exact {e:.3f} mHa'); gp.save(f'{a.out}/refined.npz', new)
            json.dump(hist, open(f'{a.out}/hist.json.part', 'w'))
    json.dump(hist, open(f'{a.out}/hist.json', 'w'))

if __name__ == '__main__':
    main()
