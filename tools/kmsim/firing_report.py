"""Summarize kmsim firing statistics: how many Toffoli-like gates fire rarely, and where they sit.

Usage: python tools/kmsim/firing_report.py OUT.bin [--stages 23708600,30769517]
"""
from __future__ import annotations

import argparse

import numpy as np


def load(path):
    with open(path, 'rb') as f:
        n = int(np.fromfile(f, np.int64, 1)[0])
        fires = np.fromfile(f, np.uint64, n).astype(np.int64)
        lines = np.fromfile(f, np.int64, n)
        nshots, bad, dirty = (int(x) for x in np.fromfile(f, np.uint64, 3))
    return fires, lines, nshots, bad, dirty


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--stages', default='23708600,30769517', help='body-line cut points between stages')
    a = ap.parse_args()
    fires, lines, nshots, bad, dirty = load(a.out)
    cuts = [0] + [int(x) for x in a.stages.split(',')] + [1 << 62]
    names = ['forward', 'per-position loop', 'reverse'][:len(cuts) - 1]
    stage = np.searchsorted(np.array(cuts[1:]), lines, side='right')
    p = fires / nshots
    print(f'{len(fires)} Toffoli-like gates, {nshots} shots; shots with input not restored {bad}, dirty scratch {dirty}')
    print(f'never fired: {int((fires == 0).sum())}')
    hdr = 'threshold   #gates  share   sum of fire prob (upper bound on added failure rate)'
    print(hdr)
    for thr in (0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 1e-2):
        m = p <= thr
        print(f'p <= {thr:<7g} {int(m.sum()):>8} {m.mean():6.2%}   {p[m].sum():.3e}   by stage: ' +
              ', '.join(f'{nm} {int((m & (stage == i)).sum())}' for i, nm in enumerate(names)))
    # Gates that always fire (product constant 1) are replaceable by Cliffords.
    print(f'always fired (p = 1): {int((fires == nshots).sum())}')
    hist = np.histogram(np.log10(np.clip(p, 1e-7, 1)), bins=[-7.1, -5, -4, -3, -2, -1, -0.30103, -0.0001, 0.0001])[0]
    print('fire-probability histogram (log10 bins <-5, -5..-4, -4..-3, -3..-2, -2..-1, -1..log 0.5, 0.5..1, =1):', hist.tolist())


if __name__ == '__main__':
    main()
