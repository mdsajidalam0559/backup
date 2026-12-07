"""Match DQI probe register values against the true error locator sigma and evaluator Omega.

sigma(z) = prod_k (1 - X_k z), X_k = alpha^{pos_k}; S(z) = sum_{i<70} S_i z^i; Omega = sigma*S mod z^70.
For each shot, for each syndrome register, report whether its value equals a coefficient of sigma or Omega,
possibly scaled by one per-shot constant (we try c = 1 and c = each register value / sigma_w etc.).

Usage: python tools/dqi_state_match.py work/dqi/probe_fwd.npz
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'data' / 'verifiers'))
import kickmix as km  # noqa: E402
from dqi import verify_submission_dqi as V  # noqa: E402

T = V.FieldTables(km.GF2Field(12))
O = T.order


def mul(a, b):
    if a == 0 or b == 0:
        return 0
    return int(T.antilog[(T.log[a] + T.log[b]) % O])


def inv(a):
    return int(T.antilog[(-T.log[a]) % O])


def pmul(p, q, trunc=None):
    out = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a:
            for j, b in enumerate(q):
                if b:
                    out[i + j] ^= mul(a, b)
    return out[:trunc] if trunc else out


def main():
    d = np.load(sys.argv[1])
    w, pos, val, syn, sv = d['weights'], d['positions'], d['values'], d['syndromes'], d['s_vals']
    for k in sorted(set(w.tolist()), reverse=True):
        if k < 18:
            continue
        idx = np.flatnonzero(w == k)[:6]
        for s in idx:
            locs = [int(T.antilog[p % O]) for p in pos[s, :k]]
            sigma = [1]
            for X in locs:
                sigma = pmul(sigma, [1, X])
            Om = pmul(sigma, [int(v) for v in syn[s]], trunc=70)
            regs = [int(v) for v in sv[s]]
            sig_set = {c: i for i, c in enumerate(sigma)}
            om_set = {c: i for i, c in enumerate(Om) if c}
            # try a per-shot scale c so that many registers equal c*sigma_i
            best = (0, None)
            for c in set(regs[:8]) | {1}:
                if c == 0:
                    continue
                ci = inv(c) if c else 0
                hits = sum(1 for r in regs if r and mul(r, ci) in sig_set)
                best = max(best, (hits, c))
            raw_sig = [sig_set.get(r) for r in regs]
            raw_om = [om_set.get(r) for r in regs]
            print(f'w={k} shot {s}: deg sigma {len(sigma)-1}, deg Omega {max([i for i,c in enumerate(Om) if c], default=-1)}; '
                  f'regs equal to a sigma coef: {sum(x is not None for x in raw_sig)}, to an Omega coef: '
                  f'{sum(x is not None for x in raw_om)}, best scaled-sigma hits {best[0]}')
            if s == idx[0]:
                print('   reg -> sigma index:', ''.join('.' if x is None else ('*' if x > 35 else chr(48 + x % 75)) for x in raw_sig))
                print('   reg -> Omega index:', ''.join('.' if x is None else chr(48 + x % 75) for x in raw_om))
                print('   regs == syndrome? ', ''.join('s' if regs[i] == int(syn[s, i]) else '.' for i in range(70)))


if __name__ == '__main__':
    main()
