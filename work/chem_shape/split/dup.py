"""Duplicate-and-prune transform: each group (B,C) -> 2 copies holding all B vectors; the C term columns (rotated to
the eigenbasis of the group's column energies) are dealt alternately to the copies (lossless); then each copy is
OBS-pruned to B' in `stages` steps with exact weight sweeps between steps; finally columns padded/truncated to C'."""
import argparse, os, numpy as np, grow_prune as gp, lib
ap = argparse.ArgumentParser(); ap.add_argument('--init', required=True); ap.add_argument('--B', type=int, required=True)
ap.add_argument('--C', type=int, required=True); ap.add_argument('--stages', type=int, default=8)
ap.add_argument('--deal', default='alt', choices=['alt', 'half']); ap.add_argument('--out', required=True)
a = ap.parse_args(); rng = np.random.default_rng(0)
Ms, ev, V = lib.load_M(); groups = gp.load(a.init)
new = []
for U, W in groups:
    U = gp.unit(U); S = W.T @ gp.gram(U, 0) @ W; mu, Z = np.linalg.eigh(S); Wr = W @ Z[:, ::-1]
    c = Wr.shape[1]; i1 = np.arange(0, c, 2) if a.deal == 'alt' else np.arange(c // 2); i2 = np.setdiff1d(np.arange(c), i1)
    new += [(U.copy(), Wr[:, i1]), (U.copy(), Wr[:, i2])]
gp.log(f'duplicated: {gp.shape_str(new)} err {gp.exact_err(new, Ms):.3f}')
n0 = len(new[0][0])
for s in range(a.stages):
    tgt = int(round(n0 - (n0 - a.B) * (s + 1) / a.stages))
    new = [gp.prune_vectors(U, W, len(U) - tgt, mode='obsw')[:2] for U, W in new]
    e0 = gp.exact_err(new, Ms); new, e1 = gp.weight_sweeps(new, Ms, 2)
    gp.log(f'stage {s+1}: B={tgt} after prune {e0:.3f} after sweeps {e1:.3f}')
new = [(U, gp.pad_cols(W, a.C, rng)) if W.shape[1] < a.C else (U, gp.truncate_cols(U, W, a.C)[0]) for U, W in new]
new, e = gp.weight_sweeps(new, Ms, 3); gp.log(f'final {gp.shape_str(new)} {e:.3f}')
os.makedirs(a.out, exist_ok=True); gp.save(f'{a.out}/dup.npz', new)
