# Copyright 2026 Syed Asad Ali. Apache-2.0. Credits: Opus and Astra.
# Modified 2026: new analysis helper (not part of the original source).
"""Probe whether a padded plan admits a codim-1 high cache (68 ANDs instead of 69 at 1,220 rows).

For an emitted plan (plan_state.json with explicit products and padding completion): the high
factor functions of all products, the constant and the 7 high address bits span a space S of
truth tables over the NHIGH high values; the pure-high polarisation corrections (35 bits) must
lie in the same cache space H.  Prints dim S, and for H = S (if dim S < NHIGH) how many
correction bits fall outside it (the high_subspace_emitter 'obstruction').
usage: high_span_probe.py <words npz> <plan_state.json>
"""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for d in ('compiler', 'scripts'):
    sys.path.insert(0, str(ROOT / d))
from planner import complete_words, cross_tensor, basis, reduce
from parity_recover import outer
from transport_cuts import coordinate_basis, coordinates
from extract_matching import bitinds
from padding_completion import apply_padding_completion
import layout as _layout


def truth_of_anf(anf, n):
    return sum((sum(1 for m in bitinds(anf) if (h & m) == m) & 1) << h for h in range(n))


def probe(W, s):
    k = s['k']
    words = apply_padding_completion(s, complete_words(np.asarray(W, dtype=np.uint8)))
    L = _layout.for_rows(len(words)); NH = L.NHIGH; NSLOTS = L.NSLOTS
    D = []
    for p in s['explicit_products']:
        D.append(outer(p['l1'], p['out']))
        if p['l2']: D.append(outer(p['l2'], p['out']))
    co = coordinate_basis(D); T = cross_tensor(words, k); hs = [0] * len(D)
    for h in range(1, NH):
        for i in bitinds(coordinates(T[h], co)): hs[i] |= 1 << h
    funcs = [(1 << NH) - 1] + [sum(((h >> b) & 1) << h for h in range(NH)) for b in range(L.NHBITS)]
    funcs += [truth_of_anf(x, NH) for x in hs if x]
    S = basis(funcs)
    rankT = len(basis(T[1:]))
    # corrections, as in emit_plan
    ps = []; pos = 0
    for p in s['explicit_products']:
        h2 = hs[pos]; pos += 1
        h1 = hs[pos] if p['l2'] else 0
        if p['l2']: pos += 1
        if h1 or h2: ps.append(dict(p, h1=h1, h2=h2))
    addr = np.arange(NSLOTS); low = addr % 16; high = addr // 16
    delta = words[:, 5 * k:5 * k + 5] ^ (words[:, 5 * k - 5:5 * k] if k else 0)
    corr = np.zeros(NSLOTS, dtype=np.uint64)
    for j in range(5): corr |= (delta[:, j].astype(np.uint64) & 127) << (7 * j)
    for p in ps:
        a = np.zeros(NSLOTS, dtype=np.uint8); b = a.copy()
        for i in bitinds(p['l1']): a ^= ((low & (i + 1)) == i + 1)
        for i in bitinds(p['l2']): b ^= ((low & (i + 1)) == i + 1)
        for i in bitinds(p['h1']): a ^= ((high & i) == i)
        for i in bitinds(p['h2']): b ^= ((high & i) == i)
        corr ^= (a & b).astype(np.uint64) * np.uint64(p['out'])
    ch = corr.reshape(NH, 16)[:, 0]
    chf = [sum(int((ch[h] >> np.uint64(bit)) & np.uint64(1)) << h for h in range(NH)) for bit in range(35)]
    obstruction = [bit for bit in range(35) if reduce(chf[bit], S)]
    return {'k': k, 'NHIGH': NH, 'cross_slice_rank': rankT, 'factor_span_dim': len(S),
            'codim1_possible_for_factors': len(S) < NH, 'correction_bits_outside': len(obstruction)}


if __name__ == '__main__':
    W = np.load(sys.argv[1])['angle_words']
    print(json.dumps(probe(W, json.loads(Path(sys.argv[2]).read_text()))))
