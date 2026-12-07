"""Compress the public (8,143,44) DF-THC solution into a smaller shape (R', 143, C') from inside its good basin.

Keeps the R' groups with the largest two-body weight mass (their vectors unchanged), keeps their existing copies,
adds C' - 44 zero copies per group, then runs exact weight sweeps (tools/chem_als.py Model.als_sweep): each term's
weights are solved exactly against everything else, so the new copies absorb what the dropped groups carried.
Optionally alternates with vector L-BFGS rounds. Saves U, w for further refinement.

Usage: python tools/chem_compress.py R C OUT.npz [--sweeps 6] [--u-iters 0] [--chem-dir work/chem]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chem_als import Model, load_T  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('R', type=int); ap.add_argument('C', type=int); ap.add_argument('out')
    ap.add_argument('--sweeps', type=int, default=6)
    ap.add_argument('--u-iters', type=int, default=0)
    ap.add_argument('--chem-dir', default='work/chem')
    a = ap.parse_args()
    d = Path(a.chem_dir)
    st = np.load(d / 'public' / 'state.npz')
    N = st['S'].shape[0]
    w0 = st['w']; R0, B, C0 = w0.shape
    U0 = st['vectors'][N:].reshape(R0, B, N)
    keep = np.sort(np.argsort(np.abs(w0).sum(axis=(1, 2)))[::-1][:a.R])
    w = np.zeros((a.R, B, a.C))
    w[:, :, :min(C0, a.C)] = w0[keep][:, :, :min(C0, a.C)]
    T = load_T(d)
    m = Model(U0[keep].copy(), w, T)
    t0 = time.time()
    print(f'kept groups {keep.tolist()}; shape ({a.R},{B},{a.C}); start error_2 {m.error2() * 1e3:.3f} mHa', flush=True)
    for s in range(a.sweeps):
        m.als_sweep()
        if a.u_iters:
            m.u_lbfgs(a.u_iters)
        print(f'sweep {s + 1}: error_2 {m.error2() * 1e3:.3f} mHa ({time.time() - t0:.0f} s)', flush=True)
        np.savez(a.out, U=m.U, W=m.w)


if __name__ == '__main__':
    main()
