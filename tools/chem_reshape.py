"""Warm-start a new DF-THC shape (R', B', C') from an extracted public state, for continuous refits.

Keeps the R' groups with the largest two-body weight mass, within each the B' vectors with the largest
sum_c |w|, all existing copies (up to C'), and adds C' - C new copies with small random weights.
Writes OUT_DIR/state.npz in the tools/chem_extract.py format (angle words of the kept vectors).

Usage: python tools/chem_reshape.py work/chem/public R B C OUT_DIR [--seed 0]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src'); ap.add_argument('R', type=int); ap.add_argument('B', type=int); ap.add_argument('C', type=int)
    ap.add_argument('out'); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    st = dict(np.load(Path(a.src) / 'state.npz'))
    w = st['w']; R0, B0, C0 = w.shape
    N = st['S'].shape[0]
    words = st['angle_words']
    two = words[N:].reshape(R0, B0, -1)
    group_mass = np.abs(w).sum(axis=(1, 2))
    groups = np.sort(np.argsort(group_mass)[::-1][:a.R])
    rng = np.random.default_rng(a.seed)
    new_w = np.zeros((a.R, a.B, a.C))
    new_words = []
    for i, g in enumerate(groups):
        keep = np.sort(np.argsort(np.abs(w[g]).sum(axis=1))[::-1][:a.B])
        cw = w[g][keep][:, :min(C0, a.C)]
        new_w[i, :, :cw.shape[1]] = cw
        if a.C > C0:
            scale = 0.05 * np.abs(cw).mean()
            new_w[i, :, C0:] = scale * rng.standard_normal((a.B, a.C - C0))
        new_words.append(two[g][keep])
    st['w'] = new_w
    st['angle_words'] = np.concatenate([words[:N], np.concatenate(new_words).reshape(-1, words.shape[1])])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(a.out) / 'state.npz', **st)
    print(f'kept groups {groups.tolist()} of {R0}; shape ({a.R},{a.B},{a.C}); vectors {a.R * a.B}')


if __name__ == '__main__':
    main()
