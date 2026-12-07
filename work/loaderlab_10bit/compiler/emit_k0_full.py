# Copyright 2026 Syed Asad Ali. Apache-2.0. Credits: Opus and Astra.
# Modified 2026 for parameterized address layouts (see compiler/layout.py).
# New file (2026): ANGLE_0 emitter with a FULL low-monomial cache, derived from emit_plan.emit
# (product/correction emission) and emit_k0.emit (helper loading).  It needs
# WORK_BASE + HIGH_COMPUTES + 11 <= 128, i.e. NHIGH <= 74 (A <= 1184 addresses) with an
# 11-bit selection, so it applies to every trimmed table (8,B,44) with B <= 138, where the
# public 11-bit layout (NHIGH = 77) had room for only eight live low monomials and had to
# use the windowed schedule of emit_k0.py.  With all fifteen low monomials live, the k=0
# plan is an ordinary product plan (no windows), exactly like k >= 1.
"""ANGLE_0 emitter with all 15 low monomials cached at once (no windows)."""
import json
from pathlib import Path
import numpy as np
from parity_recover import outer, basis
from transport_cuts import coordinate_basis, coordinates
from gauge_plan_fit import cross_tensor
from extract_matching import matching, bitinds
from helper_coordinates import separate as separate_helpers
from padding_completion import apply_padding_completion
from emit_plan import mobius
import layout as _layout


def fits(num_addresses):
    L = _layout.for_addresses(num_addresses)
    return L.WORK_BASE + L.HIGH_COMPUTES + 11 <= 128


def emit(s, words, out_path):
    words = apply_padding_completion(s, words)
    L = _layout.for_rows(len(words)); NHIGH = L.NHIGH; NSLOTS = L.NSLOTS; NSEL = L.NSEL; NHC = L.HIGH_COMPUTES
    assert len(words) == NSLOTS, 'emit needs the completed table (16 rows per high value)'
    assert s['k'] == 0 and 'windows' not in s
    if 'explicit_products' in s:
        spec = s['explicit_products']; D = []
        for p in spec:
            D.append(outer(p['l1'], p['out']))
            if p['l2']: D.append(outer(p['l2'], p['out']))
        assert len(basis(D)) == len(D), 'Explicit product columns are dependent'
        cert = s['explicit_certificate']
    else:
        pairs, cert = matching(s)
        spec = [{'l1': p[2], 'l2': p[3], 'out': p[4]} for p in pairs]
        D = [x for p in pairs for x in p[:2]]
    co = coordinate_basis(D)
    target = cross_tensor(words, 0); hs = [0] * len(D)
    for h in range(1, NHIGH):
        for i in bitinds(coordinates(target[h], co)): hs[i] |= 1 << h
    ps = []; position = 0
    for p in spec:
        h2 = hs[position]; position += 1
        h1 = hs[position] if p['l2'] else 0
        if p['l2']: position += 1
        if h1 or h2: ps.append(dict(p, h1=h1, h2=h2))
    cur = words[:, :5]
    helper, high_helper = separate_helpers(((cur >> 7) ^ (cur >> 6)) & 1); hm = mobius(helper)
    lines = [f'APPEND_TO_REGISTER q{q} r0' for q in range(NSEL)] + ['REGISTER r0 "selection"']
    for j in range(5):
        lines += [f'APPEND_TO_REGISTER q{NSEL + 8 * j + b} r{j + 1}' for b in range(8)]
        lines.append(f'REGISTER r{j + 1} "word_{j}"')
    # Gauge sandwich: on the forward pass q7 starts and stays 0 until the helper is written into it;
    # on the reverse pass it turns b7 into the helper, which the helper loading below then clears.
    lines += [f'CX q{NSEL + 6 + 8 * j} q{NSEL + 7 + 8 * j}' for j in range(5)]
    hi = {1 << b: 4 + b for b in range(L.NHBITS)}; lo = {1 << b: b for b in range(4)}
    nextq = L.WORK_BASE; computes = []
    for h in range(1, NHIGH):
        if h in hi: continue
        bit = 1 << (h.bit_length() - 1); x = hi[h ^ bit]; y = hi[bit]; z = nextq; nextq += 1; hi[h] = z
        lines += [f'R q{z}', f'CCX q{x} q{y} q{z}']; computes.append((x, y, z))
    assert len(computes) == NHC
    for l in range(1, 16):
        if l in lo: continue
        bit = 1 << (l.bit_length() - 1); x = lo[l ^ bit]; y = lo[bit]; z = nextq; nextq += 1; lo[l] = z
        lines += [f'R q{z}', f'CCX q{x} q{y} q{z}']; computes.append((x, y, z))
    assert nextq <= 128, ('full low cache does not fit', nextq)

    def fanout(mask): return [NSEL + 8 * (i // 7) + i % 7 for i in bitinds(mask)]

    def physical(l, h):
        mask = 0
        for i in bitinds(l): mask ^= 1 << lo[i + 1]
        for i in bitinds(h): mask ^= 1 << hi[i]
        return mask

    for p in ps:
        a = physical(p['l1'], p['h1']); b = physical(p['l2'], p['h2'])
        ap = (a & -a).bit_length() - 1
        ops1 = [f'CX q{i} q{ap}' for i in bitinds(a ^ (1 << ap))]
        if (b >> ap) & 1: b ^= a ^ (1 << ap)
        rest = b & ~(1 << ap); bp = (rest & -rest).bit_length() - 1
        assert bp >= 0
        ops2 = [f'CX q{i} q{bp}' for i in bitinds(b ^ (1 << bp))]
        outputs = fanout(p['out']); z = outputs[0]
        fan = [f'CX q{z} q{i}' for i in outputs[1:]]
        lines += ops1 + ops2 + fan + [f'CCX q{ap} q{bp} q{z}'] + list(reversed(fan)) + list(reversed(ops2)) + list(reversed(ops1))
    # Polarisation correction (high-only and low-only ANF parts of batch 0 minus the products).
    addr = np.arange(NSLOTS); low = addr % 16; high = addr // 16
    corr = np.zeros(NSLOTS, dtype=np.uint64)
    for j in range(5): corr |= (cur[:, j].astype(np.uint64) & 127) << (7 * j)
    for p in ps:
        a = np.zeros(NSLOTS, dtype=np.uint8); b = a.copy()
        for i in bitinds(p['l1']): a ^= ((low & (i + 1)) == i + 1)
        for i in bitinds(p['l2']): b ^= ((low & (i + 1)) == i + 1)
        for i in bitinds(p['h1']): a ^= ((high & i) == i)
        for i in bitinds(p['h2']): b ^= ((high & i) == i)
        corr ^= (a & b).astype(np.uint64) * np.uint64(p['out'])
    c = corr.reshape(NHIGH, 16); ch = c[:, 0]; cl = c[0] ^ c[0, 0]
    assert np.array_equal(c, ch[:, None] ^ cl[None, :]), 'Product tensor mismatch'
    ah = mobius(ch); al = mobius(cl)
    for z in fanout(int(ah[0])): lines.append(f'X q{z}')
    for j in range(5):
        if hm[0, j]: lines.append(f'X q{NSEL + 7 + 8 * j}')
    for h in range(1, NHIGH):
        for z in fanout(int(ah[h])): lines.append(f'CX q{hi[h]} q{z}')
    for h in range(1, len(high_helper)):
        for j in range(5):
            if high_helper[h, j]: lines.append(f'CX q{hi[h]} q{NSEL + 7 + 8 * j}')
    for m in range(1, 16):
        for z in fanout(int(al[m])): lines.append(f'CX q{lo[m]} q{z}')
        for j in range(5):
            if hm[m, j]: lines.append(f'CX q{lo[m]} q{NSEL + 7 + 8 * j}')
    for x, y, z in reversed(computes[NHC:]): lines += [f'HMR q{z} b0', f'CZ q{x} q{y} if b0']
    for x, y, z in reversed(computes[:NHC]): lines += [f'HMR q{z} b0', f'CZ q{x} q{y} if b0']
    lines += [f'CX q{NSEL + 6 + 8 * j} q{NSEL + 7 + 8 * j}' for j in range(5)]
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text('\n'.join(lines) + '\n')
    report = {'k': 0, 'product_count': len(ps), 'high_cache': NHC, 'low_computes': len(computes) - NHC,
              'toffoli_count': len(ps) + len(computes), 'num_qubits': nextq, 'selection_qubits': NSEL,
              'layout': {'NHIGH': NHIGH, 'NLOW': 16, 'NSLOTS': NSLOTS, 'NHBITS': L.NHBITS},
              'instructions': len(lines), 'matching_certificate': cert, 'k0_schedule': 'full low cache (no windows)'}
    out_path.with_suffix('.plan.json').write_text(json.dumps({'report': report, 'products': ps}, indent=2) + '\n')
    return report
