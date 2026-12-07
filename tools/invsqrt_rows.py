"""Error budget of Syed's 46-qubit invsqrt integer model as a function of the last divider row.

A standalone copy of work/c10/narrow/native/candidate01/whole_model.py (Apache-2.0, Syed Asad Ali), with the last
divider row `last` as a parameter (the public circuit uses last = 35), evaluated over all x in [1, 3,133,452].
Reports max |phase - 1/sqrt(x)| / tol(x), tol = 2^-24/sqrt(x) turns (the verifier's tolerance).

Usage: python tools/invsqrt_rows.py [--last 35 34 33]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / 'external/src/invsqrt_syed/invsqrt_source/src/work/c10/narrow'
MODEL = json.loads((SRC / 'research/recompute_root/models/phasefit_z1_K7_G4_m37_virtual_quadS2_36_12c0.json').read_text())
MAX_X = 3133452
C_TABLE = np.array(MODEL['C'], dtype=np.int64)
SEED_TABLE = np.array(MODEL['U0'], dtype=np.int64)


def phase_word(x, last=35):
    leading = np.searchsorted(np.left_shift(np.ones(22, dtype=np.int64), np.arange(22)), x, side='right') - 1
    exponent = (21 - leading) // 2
    norm = x << (2 * exponent)
    Q = np.sqrt(norm << 4).astype(np.int64)
    Q -= (Q * Q > norm << 4)
    Q += ((Q + 1) * (Q + 1) <= norm << 4)
    v = Q - 4096; d = 2 * Q + 1; h = ((norm << 6) - d * d) // 64
    C = C_TABLE[v]; U0 = SEED_TABLE[v]; q = h + 512
    F = np.zeros(len(x), dtype=np.int64)
    for i in range(10):
        shift = 8 - i
        term = (C + (1 << (shift - 1))) >> shift if shift > 0 else C if shift == 0 else 2 * C + 1
        F += (2 * ((q >> i) & 1) - 1) * term
    U = U0 - F // 2
    product = U & 32767; r = 4096 - d
    phase = np.full(len(x), -((1 << 37) - (1 << 29)), dtype=np.int64)
    for j in range(9, last + 1):
        sign = (r < 0).astype(np.int64); phase -= sign << (37 - j)
        if j <= 23:
            bit = (product >> (23 - j)) & 1
            if j == 9:
                bit = -bit
            raw = 2 * r + (2 * sign - 1) * d + bit
        elif j == 24:
            raw = 2 * r + (2 * sign - 1) * d
        else:
            k = j - 26 if j >= 28 else 0; V = d // 2
            A = ((((V >> (k + 1)) + ((V >> k) & 1)) << (k + 1)) - (V & 1)) if k else V
            u = (r - 1) // 2; raw = 2 * (2 * u + sign + (2 * sign - 1) * A) + 1
        nextu = raw // 2
        nextu = ((nextu + 8192) & 16383) - 8192; r = 2 * nextu + (raw & 1)
    phase -= (r < 0).astype(np.int64) << (37 - (last + 1))
    p = (phase - 1) & ((1 << 37) - 1)
    word = ((p << exponent) + (p >> (27 - exponent))) & ((1 << 37) - 1)
    return word


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--last', type=int, nargs='+', default=[35, 34, 33])
    a = ap.parse_args()
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    exact = 1.0 / np.sqrt(xs.astype(np.float64))
    tol = 2.0 ** -24 * exact
    for last in a.last:
        w = phase_word(xs, last).astype(np.float64) / 2.0 ** 37
        err = (w - exact + 0.5) % 1.0 - 0.5  # wrap to [-1/2, 1/2)
        ratio = np.abs(err) / tol
        i = int(np.argmax(ratio))
        # Best constant offset (a global phase calibration) and the resulting max ratio.
        print(f'last row {last}: max |err|/tol = {ratio.max():.4f} at x={i + 1}; '
              f'share of x over tol: {np.mean(ratio > 1):.3e}; mean err/tol {np.mean(err / tol):+.3f}', flush=True)


if __name__ == '__main__':
    main()
