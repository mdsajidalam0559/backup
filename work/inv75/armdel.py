#!/usr/bin/env python3
"""armdel.py -- delete a Toffoli that acts only on rare (small) x, then repair the measurement-based uncompute:
at every later HMR whose measured value changed, the change D must equal a product S[u]&S[v] (or a single wire
S[u]) of wires present at that time -> insert 'CZ u v if m' ('Z u if m') right after the HMR.
Then report restoration, outcome independence and the exact phase margin on x in [1, NSMALL] + a sample.
usage: armdel.py OPIDX [OPIDX ...]   (deletes all given ops together)
"""
import sys
import numpy as np
from sim75 import parse, Sim, sample_x, margins, op_text, TOF, write_kmx

NSMALL = 4096


def solve_span(S, m, target):
    """express target (on lanes m) as XOR of wires (+const). returns (set of wires, const) or None."""
    from spanscan_lib import toint
    ones = np.full(S.shape[1], np.uint64(2**64 - 1), np.uint64)
    vecs = list(S) + [ones]
    iv, _ = toint(vecs, m)
    (t,), _ = toint([target], m)
    piv = {}  # highbit -> (vec, combo bitmask)
    for k, v in enumerate(iv):
        c = 1 << k
        while v:
            hb = v.bit_length() - 1
            if hb in piv:
                v ^= piv[hb][0]; c ^= piv[hb][1]
            else:
                piv[hb] = (v, c); break
    c = 0
    while t:
        hb = t.bit_length() - 1
        if hb not in piv:
            return None
        t ^= piv[hb][0]; c ^= piv[hb][1]
    ws = {k for k in range(S.shape[0]) if c >> k & 1}
    return ws, bool(c >> S.shape[0] & 1)


def parity_product_ops(PA, PB, b):
    (A, ca), (B, cb) = PA, PB
    z, cz = set(), set()
    neg = ca and cb
    for j in B:
        if ca: z ^= {j}
    for i in A:
        if cb: z ^= {i}
    for i in A:
        for j in B:
            if i == j: z ^= {i}
            else: cz ^= {(min(i, j), max(i, j))}
    out = [['Z', (u,), None, b, None] for u in sorted(z)] + [['CZ', uv, None, b, None] for uv in sorted(cz)]
    if neg: out.append(['NEG', (), None, b, None])
    return out


def repair(ops, dels, xs, max_rounds=6):
    new = [list(o) for k, o in enumerate(ops) if k not in dels]
    # control values at deletion times (base circuit, zero mode)
    ctl = []
    sc = Sim(xs, 37, 'zero', 0)
    def hc(i, sm):
        if i in dels:
            op = ops[i]
            m = (sm.stack[-1] if op[3] is None else sm.stack[-1] & sm.bit(op[3])) & sm.pad
            ctl.append((sm.S[op[1][0]].copy(), sm.S[op[1][1]].copy()))
    sc.run(ops, hook=hc)
    for rnd in range(max_rounds):
        sb = Sim(xs, 37, 'zero', 0)
        sn = Sim(xs, 37, 'zero', 0)
        # run both in lockstep: map indices of new to base (new has inserted ops); simpler: record HMR measured
        # values in order of appearance keyed by bit id
        vb, vn = {}, {}

        def hb(i, sm):
            op = ops[i]
            if op[0] == 'HMR':
                m = (sm.stack[-1] if op[3] is None else sm.stack[-1] & sm.bit(op[3])) & sm.pad
                vb[op[2]] = sm.S[op[1][0]] & m
        sb.run(ops, hook=hb)
        wires_at = {}

        def hn(i, sm):
            op = new[i]
            if op[0] == 'HMR':
                m = (sm.stack[-1] if op[3] is None else sm.stack[-1] & sm.bit(op[3])) & sm.pad
                vn[op[2]] = sm.S[op[1][0]] & m
                wires_at[op[2]] = (i, sm.S.copy(), m.copy())
        sn.run(new, hook=hn)
        diffs = [(b, vb[b] ^ vn[b]) for b in vn if b in vb and (vb[b] ^ vn[b]).any()]
        if not diffs:
            return new, rnd
        ins = []
        for b, D in diffs:
            i, S, m = wires_at[b]
            found = None
            for u in range(37):
                if not ((S[u] & m) ^ D).any():
                    found = ('Z', (u,)); break
            if found is None:
                for u in range(37):
                    for v in range(u + 1, 37):
                        if not ((S[u] & S[v] & m) ^ D).any():
                            found = ('CZ', (u, v)); break
                    if found: break
            if found is not None:
                ins.append((i, [[found[0], found[1], None, b, None]]))
                continue
            for A, B in ctl:
                if not ((A & B & m) ^ D).any():
                    PA, PB = solve_span(S, m, A), solve_span(S, m, B)
                    if PA is not None and PB is not None:
                        found = parity_product_ops(PA, PB, b); break
            if found is None:
                return None, f'unrepairable diff at HMR b{b} (op {i})'
            ins.append((i, found))
        for i, opl in sorted(ins, key=lambda t: t[0], reverse=True):
            for op in reversed(opl):
                new.insert(i + 1, op)
        return new, len(diffs)
    return None, 'too many rounds'


def evaluate(ops, new, xs):
    ph0 = Sim(xs, 37, 'rand', 1).run(ops).phase()
    phs = []
    for mode, seed in (('zero', 0), ('one', 0), ('rand', 1), ('rand', 2)):
        s = Sim(xs, 37, mode, seed).run(new)
        xok, d = s.final_ok()
        if not xok or d:
            return f'dirty ({mode}) {d}'
        phs.append(s.phase())
    if not all(np.array_equal(phs[0], p) for p in phs[1:]):
        return 'outcome-dependent phase'
    m0, _ = margins(xs, ph0)
    m1, _ = margins(xs, phs[0])
    ch = np.flatnonzero(phs[0] != ph0)
    return dict(min_base=int(m0.min()), min_new=int(m1.min()), n_changed=len(ch),
                xs_changed=xs[ch][:10].tolist(), worst_changed=int(m1[ch].min()) if len(ch) else None)


if __name__ == '__main__':
    h, ops = parse('base.kmx')
    dels = set(int(a) for a in sys.argv[1:] if a.isdigit())
    xs = np.unique(np.concatenate([np.arange(1, NSMALL + 1), sample_x(1 << 13, seed=8)]))
    new, info = repair(ops, dels, xs)
    if new is None:
        print('FAIL', sorted(dels), info); sys.exit(1)
    print('deleted', [op_text(ops[d]) for d in sorted(dels)], 'repair rounds', info,
          'inserted', len(new) - (len(ops) - len(dels)))
    print(evaluate(ops, new, xs))
    if '--write' in sys.argv:
        write_kmx('cand.kmx', h, new)
        print('wrote cand.kmx')
