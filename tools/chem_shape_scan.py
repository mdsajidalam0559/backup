"""Scan the competition's heuristic cost model over factorization shapes (R, B, C) and brot.

T_total = angles + outer + inner + givens;  Q_total = outer_p + inner_p + J*brot + max(outer_t, inner_t, ang_t).
The angle loaders are not modelled exactly: their Toffolis scale with the public loaders' measured rate per
(address x angle-bit) (4057 Toffolis per pass for 1220 addresses x 75 angles x 8 bits), and their temporary
qubits are taken as 128 - selection - J*brot (the cap, as in the public build).

Usage: python tools/chem_shape_scan.py [--brot 8] [--J 5] [--top 40]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'data' / 'verifiers'))
from dfthcsos.verify import heuristic_costs  # noqa: E402

N = 76
LAMBDA_EFF = 46.916  # public value, ~at the provable floor 46.787
RATE = 4057 / (1220 * 75 * 8)  # public loaders: Toffolis per pass per (address x angle-bit)


def evaluate(R, B, C, brot, J, rate=RATE):
    try:
        h = heuristic_costs(N, R, B, C, brot)
    except (ValueError, ZeroDivisionError):
        return None
    addresses = N + R * B
    sel = math.ceil(math.log2(addresses))
    ang_t = 128 - sel - J * brot
    if ang_t < 0:
        return None
    t_ang = 2 * rate * addresses * 75 * brot
    T = t_ang + h['toffoli']
    Q = h['persistent_qubits'] + J * brot + max(h['temporary_qubits'], ang_t)
    return dict(R=R, B=B, C=C, brot=brot, T=T, Q=Q, TQ=T * Q, t_ang=t_ang, inner_t=h['inner_state_prep_temporary_qubits'],
                inner_T=h['inner_state_prep_toffoli'], outer_t=h['outer_state_prep_temporary_qubits'],
                addresses=addresses, RC=R * C, RCB=R * C * B)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--brot', type=int, default=8)
    ap.add_argument('--J', type=int, default=5)
    ap.add_argument('--top', type=int, default=30)
    a = ap.parse_args()
    pub = evaluate(8, 143, 44, a.brot, a.J)
    print('public (8,143,44):', {k: round(v, 1) if isinstance(v, float) else v for k, v in pub.items()})
    rows = []
    for R in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32):
        for B in range(8, 400):
            for C in range(4, 200, 2):
                r = evaluate(R, B, C, a.brot, a.J)
                if r:
                    rows.append(r)
    # Capacity proxy: the public shape's R*C (two-body terms) and R*B (vectors). Report shapes whose T*Q is at
    # least 10% lower and whose R*C and R*B are within 0.7x..: those are the interesting ones to train.
    print(f'{len(rows)} shapes evaluated')
    for label, cond in [
        ('same or more capacity (RC >= 352 and RB >= 1144)', lambda r: r['RC'] >= 352 and r['R'] * r['B'] >= 1144),
        ('RC >= 300, RB >= 900', lambda r: r['RC'] >= 300 and r['R'] * r['B'] >= 900),
        ('any', lambda r: True),
    ]:
        sel = sorted((r for r in rows if cond(r)), key=lambda r: r['TQ'])[:a.top]
        print(f'\n== best T*Q, {label}:')
        for r in sel:
            print(f"  R={r['R']:>2} B={r['B']:>3} C={r['C']:>3}  T={r['T']:>8.0f} Q={r['Q']:>4}  TQ/pub={r['TQ']/pub['TQ']:.3f}  "
                  f"inner_t={r['inner_t']:>3} inner_T={r['inner_T']:>5} t_ang={r['t_ang']:>6.0f} RC={r['RC']} RB={r['R']*r['B']}")


if __name__ == '__main__':
    main()
