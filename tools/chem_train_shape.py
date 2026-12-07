"""Train a DF-THC factorization of a given shape from scratch with the starter kit's JAX trainer.

Targets error_2 (lambda_eff is provably pinned, so rho ~ 0), to measure the attainable continuous error floor of a
shape. Writes OUT.npz (the trainer's solution format) and prints its error trajectory.

Usage: python tools/chem_train_shape.py STARTER_ROOT FCIDUMP R B C EPOCHS OUT.npz [--lr 1e-3] [--rho 0] [--eps 0.005]
       [--seed 0] [--seed-solution path.npz]
"""
from __future__ import annotations

import argparse
import os
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('starter_root'); ap.add_argument('fcidump')
    ap.add_argument('R', type=int); ap.add_argument('B', type=int); ap.add_argument('C', type=int)
    ap.add_argument('epochs', type=int); ap.add_argument('out')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--rho', type=float, default=0.0)
    ap.add_argument('--eps', type=float, default=0.005)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--seed-solution', default=None)
    ap.add_argument('--print-interval', type=int, default=500)
    a = ap.parse_args()
    sys.path.insert(0, a.starter_root)
    os.chdir(a.starter_root)
    from starter.task1_factorization import train_df_thc_qaggle as T
    t0 = time.time()
    params, values = T.train_df_thc(a.fcidump, -22140.27335, rank=a.R, bases=a.B, copies=a.C, epochs=a.epochs,
                                    lr=a.lr, epsilon_dfthc=a.eps, rho=a.rho, seed=a.seed,
                                    print_interval=a.print_interval, seed_solution_file=a.seed_solution,
                                    output_file=os.path.abspath(a.out))
    keys = [k for k in ('epsilon_fro', 'error_h2', 'Lambda', 'E_gap', 'lambda_eff') if k in values]
    print('FINAL', {k: float(values[k]) for k in keys}, f'{time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
