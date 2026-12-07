"""Bit-0 linear edits for goodpjw window (group-start) loaders: a release op XORs its feature into the outputs of a
30-bit mask before measuring it away; the final section XORs live qubits into each output.  We record the value of
every released feature and every final-section qubit, and toggle mask bits / final bits of the bit-0 outputs."""
import sys, pickle, numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/word_descent')
from emit30 import controls, NV, ADDR, word_bits
from lin0 import gf2_solve

def bits(x):
    v = np.unpackbits(np.frombuffer(x, np.uint8), bitorder='little')
    return frozenset(np.nonzero(v[:128])[0].tolist()), bool(v[128])

def analyse(b, sel, wq, zin):
    """simulate the window program; returns list of (offset, value) for releases, final qubit values, final offset"""
    inv = lambda s: s[::-1]
    S = np.zeros((128, NV), bool); S[wq] = zin
    for i_, q in enumerate(sel): S[q] = (ADDR >> i_) & 1
    def run(ops):
        for t in ops:
            if t[0] == 'CX': S[t[2]] ^= S[t[1]]
            elif t[0] == 'X': S[t[1]] ^= True
            elif t[0] == 'CCX': S[t[3]] ^= S[t[1]] & S[t[2]]
            elif t[0] == 'HMR': S[t[1]] = False
    outq = [wq[7 * j + i] for j in range(5) for i in range(6)]
    run([('CX', wq[7 * j + 5], wq[7 * j + 6]) for j in range(5)])
    rel = []; i = 0; first = None
    while b[i] != 3:
        if b[i] < 2:
            p = i + (2 if b[i] == 0 else 5); pre, qa, qb = controls(*bits(b[p:p + 17]), *bits(b[p + 17:p + 34]))
            if b[i] == 0:
                run(pre + [('CCX', qa, qb, b[i + 1])] + inv(pre)); first = first or (b[i + 1], qa, qb)
            else:
                m = int.from_bytes(b[i + 1:i + 5], 'little'); tg = [outq[j] for j in range(30) if m >> j & 1]; fan = [('CX', tg[0], q) for q in tg[1:]]
                run(pre + fan + [('CCX', qa, qb, tg[0])] + inv(fan) + inv(pre))
            i = p + 34
        else:
            q, m, n = b[i + 1], int.from_bytes(b[i + 2:i + 6], 'little'), int.from_bytes(b[i + 40:i + 42], 'little')
            run([('CX', q, r) for r in sorted(bits(b[i + 6:i + 23])[0])])
            rel.append((i, q, S[q].copy()))
            run([('CX', q, outq[j]) for j in range(30) if m >> j & 1] + [('HMR', q)])
            i += 42 + 2 * n
    fin = i
    finvals = S.copy()      # values at the start of the final section (final section reads qubits, writes outputs)
    return rel, finvals, fin, first

def span_info(b, sel, wq, zin):
    rel, finvals, fin, first = analyse(b, sel, wq, zin)
    outq = set(wq[7 * j + i] for j in range(5) for i in range(6))
    finq = [q for q in range(128) if q not in outq and finvals[q].any()]
    return rel, finvals, finq, fin

def edit_window(b, sel, wq, zin, deltas):
    """deltas {slot j: NV bool}. Express each as XOR of released features + final-section qubits (+const); edit bytes."""
    rel, finvals, finq, fin = span_info(b, sel, wq, zin)
    cols = [v for (_, _, v) in rel] + [finvals[q] for q in finq] + [np.ones(NV, bool)]
    A = np.array(cols, np.uint8).T
    bb = bytearray(b)
    for j, d in deltas.items():
        x = gf2_solve(A, d.astype(np.uint8))
        assert x is not None, f'delta slot {j} not in window span'
        o = 6 * j
        for idx in np.nonzero(x[:len(rel)])[0]:
            off = rel[idx][0]
            m = int.from_bytes(bb[off + 2:off + 6], 'little') ^ (1 << o)
            bb[off + 2:off + 6] = m.to_bytes(4, 'little')
        row = fin + 1 + 17 * o
        v = np.unpackbits(np.frombuffer(bytes(bb[row:row + 17]), np.uint8), bitorder='little')
        for t, q in enumerate(finq):
            if x[len(rel) + t]: v[q] ^= 1
        if x[-1]: v[128] ^= 1
        bb[row:row + 17] = np.packbits(v, bitorder='little').tobytes()
    return bytes(bb)
