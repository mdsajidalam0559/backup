"""decode9.py -- decode a wired chemistry loader CIRCUIT (goodpjw/Aaron emitter layout) into goodpjw's desc format.

decode(k, stage, W) -> P dict with keys early, cols, B, U, V, M, R (as in gp29_desc.pkl) plus
  F    : (99, NV) bool feature truth tables in goodpjw order (1, 11 address bits, 5 quads, bank ANDs, [e1, e3], 6 low ANDs, mixed)
  gens : list of 77-bank bool vectors (7 bank bits + bank AND functions), as lib7.features returns
lib7.features is patched (install()) to return P['F'], P['gens'] when present, so the s7/s8 block tools run unchanged.
Check: reconstruct(P) == D_k on the 30 effective outputs.
"""
import sys
import numpy as np
sys.path[:0] = ['/home/sajid/Work/google_quantum_ai/work/loader_attack/s7', '/home/sajid/Work/google_quantum_ai/data/verifiers']
import kickmix as km
import lib7

NV = 1219
ADDR = np.arange(NV)
BANK, LOW = ADDR >> 4, ADDR & 15
OUTS = [o for o in range(35) if o % 7 != 6]
QUADS = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3)]


def word_bits(W, k):
    if k < 0:
        return np.zeros((35, NV), bool)
    return np.stack([((W[:, 5 * k + j] >> i) & 1).astype(bool) for j in range(5) for i in range(7)])


def read(path):
    c = km.Circuit.from_file(path)
    regs, items, ops = {}, {}, []
    for line in str(c).splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == 'REGISTER':
            regs[t[1]] = t[2].strip('"')
        elif t[0] == 'APPEND_TO_REGISTER':
            items.setdefault(t[2], []).append(int(t[1][1:]))
        else:
            ops.append((t[0],) + tuple(int(x[1:]) for x in t[1:] if x[0] == 'q'))
    by = {regs[r]: items[r] for r in regs}
    return ops, by['selection'], [q for j in range(5) for q in by[f'word_{j}']], c.num_qubits


class GF2:
    """incremental basis over python ints with combination tracking"""
    def __init__(self):
        self.b = {}

    def red(self, v, c=0):
        while v:
            t = v.bit_length() - 1
            if t not in self.b:
                return v, c
            pv, pc = self.b[t]
            v ^= pv
            c ^= pc
        return 0, c

    def add(self, v, c):
        v, c = self.red(v, c)
        if v:
            self.b[v.bit_length() - 1] = (v, c)
            return True
        return False


def tt(f):
    return int.from_bytes(np.packbits(np.asarray(f, bool), bitorder='little').tobytes(), 'little')


def decode(k, stage, W):
    ops, sel, wq, nq = read(f'{stage}/angle_k_{k}.kmb')
    wqset = set(wq)
    S = np.zeros((nq, NV), bool)
    zin = word_bits(W, k - 1)
    S[wq] = zin
    for i, q in enumerate(sel):
        S[q] = (ADDR >> i) & 1
    anc, prods = [], []
    for t in ops:
        g = t[0]
        if g == 'CX':
            S[t[2]] ^= S[t[1]]
        elif g == 'X':
            S[t[1]] ^= True
        elif g == 'CCX':
            a, b = S[t[1]].copy(), S[t[2]].copy()
            (prods if t[3] in wqset else anc).append((a, b))
            S[t[3]] ^= a & b
        elif g == 'HMR':
            S[t[1]] = False
        elif g in ('CZ', 'Z'):
            pass
        else:
            raise ValueError(t)
    Dk = (S[wq] ^ zin)                                        # 35 x NV, loader's net XOR
    # features in emission order
    F = [np.ones(NV, bool)] + [((ADDR >> i) & 1).astype(bool) for i in range(11)]
    F += [(((LOW >> x) & 1) & ((LOW >> y) & 1)).astype(bool) for x, y in QUADS]
    af = [a & b for a, b in anc]
    kinds = []
    for f in af:
        lowdep = any(len(set(f[BANK == h].tolist())) > 1 for h in range(77))
        bankdep = any(len(set(f[LOW == l].tolist())) > 1 for l in range(16))
        kinds.append('bank' if not lowdep else ('low' if not bankdep else 'mixed'))
    F += af
    F = np.array(F)
    nb = kinds.count('bank')
    nmix = kinds.count('mixed')
    # gens: 7 bank bits + bank AND functions on 77 banks
    rep = np.array([np.nonzero(BANK == h)[0][0] for h in range(77)])
    gens = [np.array([(h >> i) & 1 for h in range(77)], bool) for i in range(7)]
    gens += [f[rep] for f, kd in zip(af, kinds) if kd == 'bank'][:68]
    # mixed features -> cols, B
    cols, B = [], []
    for f, kd in zip(af, kinds):
        if kd != 'mixed':
            continue
        lows = sorted(set(LOW[f].tolist()))
        if len(lows) != 1:
            continue                                          # Aaron-style fully mixed cached AND
        cols.append(lows[0])
        B.append(np.array([f[(BANK == h) & (LOW == lows[0])].any() for h in range(77)], bool))
    colset = []
    for c in cols:
        if c not in colset:
            colset.append(c)
    # express operands in feature basis
    base = GF2()
    for i, f in enumerate(F):
        assert base.add(tt(f), 1 << i), f'feature {i} dependent'
    nf = len(F)

    def coeffs(f):
        r, c = base.red(tt(f))
        assert r == 0, 'operand not in feature span'
        return np.array([(c >> i) & 1 for i in range(nf)], np.uint8)
    U = np.array([coeffs(a) for a, b in prods])
    V = np.array([coeffs(b) for a, b in prods])
    # outputs: D_o = sum_n M[n,o] p_n + R[o] . F
    pb = GF2()
    for i, f in enumerate(F):
        pb.add(tt(f), 1 << i)
    P_tt = [(a & b) for a, b in prods]
    for n, p in enumerate(P_tt):
        assert pb.add(tt(p), 1 << (nf + n)), f'product {n} dependent'
    M = np.zeros((len(prods), 30), np.uint8)
    R = np.zeros((30, nf), np.uint8)
    for j, o in enumerate(OUTS):
        r, c = pb.red(tt(Dk[o]))
        assert r == 0, f'output {o} not in span'
        for i in range(nf):
            R[j, i] = (c >> i) & 1
        for n in range(len(prods)):
            M[n, j] = (c >> (nf + n)) & 1
    P = dict(early=0 if nb == 68 else -1, cols=tuple(colset), B=np.array(B, np.uint8), U=U, V=V, M=M, R=R,
             F=F, gens=gens, kinds=kinds, nb=nb, nmix=nmix, D=Dk)
    return P


def install():
    orig = lib7.features

    def feats(P):
        if 'F' in P:
            return P['F'], P['gens']
        return orig(P)
    lib7.features = feats
    for mod in list(sys.modules.values()):
        if getattr(mod, 'features', None) is orig:
            mod.features = feats


if __name__ == '__main__':
    import pickle
    stage = '/home/sajid/Work/google_quantum_ai/work/v44/stage/dfthcsos'
    W = np.load(f'{stage}/submission.npz')['angle_words'].astype(np.int64)
    out = {}
    for k in map(int, sys.argv[1:]):
        P = decode(k, stage, W)
        install()
        rec = lib7.reconstruct(P)
        ok = np.array_equal(rec, P['D'][OUTS])
        out[k] = P
        print(k, 'products', len(P['U']), 'bank/low/mixed', P['nb'], P['kinds'].count('low'), P['nmix'], 'cols', P['cols'],
              'reconstruct==D', ok, flush=True)
    pickle.dump(out, open('/home/sajid/Work/google_quantum_ai/work/loader_attack/s9/desc44.pkl', 'wb'))
