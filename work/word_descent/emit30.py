# Emitter code from goodpjw2008 v30 notebook cell 5 (Apache-2.0), lines 12-136
import io, zlib, numpy as np
import kickmix as km
NV, OUTS = 1219, [o for o in range(35) if o % 7 != 6]
ADDR = np.arange(NV); BANK, LOW = ADDR >> 4, ADDR & 15
LOW_ANDS = [((2,), 3), ((0, 1), 2), ((0, 1), 3), ((0, 2), 3), ((1, 2), 3), ((0, 1, 2), 3)]
QUADS = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3)]
fun = lambda f: int.from_bytes(np.packbits(np.asarray(f, bool), bitorder='little').tobytes(), 'little')

class Lin:                                            # write a function of the address as an XOR of tracked qubits
    def __init__(self): self.b = {}; self.add(fun(np.ones(NV, bool)), frozenset(['1']))
    def red(self, v, c):
        while v:
            t = v.bit_length() - 1
            if t not in self.b: return v, c
            pv, pc = self.b[t]; v ^= pv; c = c ^ pc
        return 0, c
    def add(self, v, c):
        v, c = self.red(v, c)
        if v: self.b[v.bit_length() - 1] = (v, c)
    def expr(self, v):
        r, c = self.red(v, frozenset()); assert r == 0
        return c - {'1'}, '1' in c

def controls(su, cu, sv, cv):                         # CNOTs that put u and v on two qubits
    for qa in sorted(su):
        inA = qa in sv; s2 = (sv ^ su) if inA else sv; cand = [q for q in s2 if q != qa]
        if cand: break
    qb = min(cand); pre = [('CX', q, qa) for q in sorted(su) if q != qa] + ([('X', qa)] if cu else [])
    pre += [('CX', q, qb) for q in sorted(s2) if q not in (qb, qa)] + ([('CX', qa, qb)] if inA else [])
    return pre + ([('X', qb)] if cv ^ (cu if inA else False) else []), qa, qb

def build_loader(P, sel, wq, anc0=46):
    inv = lambda s: s[::-1]; swap = P['early'] > 0; nb, nmix = (66, 9) if swap else (68, 8); ops, names, recs, L = [], ['1'], [], Lin(); free = iter(range(anc0, 128))
    def track(q, f): names.append(q); L.add(f, frozenset([q]))
    for i, q in enumerate(sel): track(q, fun((ADDR >> i) & 1))
    for j, (x, y) in enumerate(QUADS):
        ops.append(('CX', wq[7 * j + 5], wq[7 * j + 6])); track(wq[7 * j + 6], fun((LOW >> x) & 1 & (LOW >> y)))
    def compute(u, v, q=None):
        pre, qa, qb = controls(*L.expr(u), *L.expr(v)); q = next(free) if q is None else q
        ops.extend(pre + [('CCX', qa, qb, q)] + inv(pre)); return q, pre, qa, qb
    def uncompute(q, pre, qa, qb): ops.extend(pre + [('HMR', q), ('CZ', qa, qb)] + inv(pre))
    def cache(u, v): recs.append(compute(u, v)); track(recs[-1][0], u & v)
    gens = [sum(((x >> i) & 1) << x for x in range(77)) for i in range(7)]
    up = lambda b: fun(np.array([(b >> i) & 1 for i in range(77)], bool)[BANK])
    def pair(row):
        u = v = 0
        for i in row[:3]: u ^= gens[i] if i < 255 else 0
        for i in row[3:]: v ^= gens[i] if i < 255 else 0
        return u, v
    for row in P['ands'][:nb]:
        u, v = pair(row); gens.append(u & v); cache(up(u), up(v))
    if swap:                                          # e1 and e3 share one ancilla: e1 first, e3 after the early products
        (u1, v1), (u3, v3) = pair(P['ands'][66]), pair(P['ands'][67]); e1 = compute(up(u1), up(v1)); names += [e1[0], e1[0]]; i1, i3 = len(names) - 2, len(names) - 1
    lb = [fun((LOW >> i) & 1) for i in range(4)]
    for s, t in LOW_ANDS:
        u = fun(np.ones(NV, bool))
        for x in s: u &= lb[x]
        cache(u, lb[t])
    for g in range(nmix): recs.append(compute(fun(LOW == P['cols'][0 if g < nmix - 4 else 1]), fun(P['B'][g][BANK]))); names.append(recs[-1][0])
    sup = lambda bits, skip=(): (frozenset(names[i] for i in np.nonzero(bits)[0] if i and i not in skip), bool(bits[0]))
    def product(u, v, m):
        pre, qa, qb = controls(*sup(u), *sup(v)); tg = [wq[OUTS[i]] for i in np.nonzero(m)[0]]; fan = [('CX', tg[0], q) for q in tg[1:]]
        ops.extend(pre + fan + [('CCX', qa, qb, tg[0])] + inv(fan) + inv(pre))
    prods = list(zip(P['U'], P['V'], P['M']))
    for p in prods[:P['early']]: product(*p)
    if swap:
        assert not any(p[0][i3] or p[1][i3] for p in prods[:P['early']]) and not any(p[0][i1] or p[1][i1] for p in prods[P['early']:])
        ops.extend([('CX', e1[0], wq[o]) for i, o in enumerate(OUTS) if P['R'][i][i1]]); uncompute(*e1); e3 = compute(up(u3), up(v3), e1[0])
    for p in prods[P['early']:]: product(*p)
    for i, o in enumerate(OUTS):
        s, c = sup(P['R'][i], (i1,) if swap else ()); ops += [('CX', q, wq[o]) for q in sorted(s)] + ([('X', wq[o])] if c else [])
    for n, r in enumerate(reversed(recs)):
        if swap and n == nmix + 6: uncompute(*e3)
        uncompute(*r)
    ops += [('CX', wq[7 * j + 5], wq[7 * j + 6]) for j in reversed(range(5))]
    out = []
    for t in ops:
        if out and out[-1] == t and t[0] in ('CX', 'X'): out.pop()
        else: out.append(t)
    return out

def read_loader(path):                                # header lines, operations and registers of a loader file
    c = km.Circuit.from_file(path, 'kmb'); b = io.BytesIO(); c.to_file(b, format='kmx'); hdr, regs, items, ops = [], {}, {}, []
    for line in b.getvalue().decode().splitlines():
        t = line.split()
        if not t: continue
        if t[0] == 'REGISTER': regs[t[1]] = t[2].strip('"'); hdr.append(line)
        elif t[0] == 'APPEND_TO_REGISTER': items.setdefault(t[2], []).append(int(t[1][1:])); hdr.append(line)
        else: ops.append((t[0],) + tuple(int(x[1:]) for x in t[1:] if x[0] == 'q'))
    by = {regs[r]: items[r] for r in regs}
    return hdr, ops, by['selection'], [q for j in range(5) for q in by[f'word_{j}']]

def run_loader(ops, sel, wq, zin):                    # values of the word bits after the loader, for all 1,219 addresses
    S = np.zeros((1 + max(max(t[1:]) for t in ops), NV), bool); S[wq] = zin
    for i, q in enumerate(sel): S[q] = (ADDR >> i) & 1
    for t in ops:
        if t[0] == 'CX': S[t[2]] ^= S[t[1]]
        elif t[0] == 'X': S[t[1]] ^= True
        elif t[0] == 'CCX': S[t[3]] ^= S[t[1]] & S[t[2]]
        elif t[0] == 'HMR': S[t[1]] = False           # measured ancilla; the CZ after it repairs the phase
        else: assert t[0] in ('CZ', 'Z'), t
    return S[wq].copy()

def word_bits(W, k): return np.zeros((35, NV), bool) if k < 0 else np.stack([((W[:, 5 * k + j] >> i) & 1).astype(bool) for j in range(5) for i in range(7)])

def build_window(b, wq):                              # a sliding-window loader: A = compute a feature, W = add a word product, D = release a feature
    inv = lambda s: s[::-1]; bits = lambda x: (lambda v: (frozenset(np.nonzero(v[:128])[0].tolist()), bool(v[128])))(np.unpackbits(np.frombuffer(x, np.uint8), bitorder='little'))
    outq = [wq[7 * j + i] for j in range(5) for i in range(6)]; ops = [('CX', wq[7 * j + 5], wq[7 * j + 6]) for j in range(5)]; i, first = 0, None
    while b[i] != 3:
        if b[i] < 2:
            p = i + (2 if b[i] == 0 else 5); pre, qa, qb = controls(*bits(b[p:p + 17]), *bits(b[p + 17:p + 34]))
            if b[i] == 0: ops += pre + [('CCX', qa, qb, b[i + 1])] + inv(pre); first = first or (b[i + 1], qa, qb)
            else:
                m = int.from_bytes(b[i + 1:i + 5], 'little'); tg = [outq[j] for j in range(30) if m >> j & 1]; fan = [('CX', tg[0], q) for q in tg[1:]]; ops += pre + fan + [('CCX', qa, qb, tg[0])] + inv(fan) + inv(pre)
            i = p + 34
        else:
            q, m, n = b[i + 1], int.from_bytes(b[i + 2:i + 6], 'little'), int.from_bytes(b[i + 40:i + 42], 'little')
            ops += [('CX', q, r) for r in sorted(bits(b[i + 6:i + 23])[0])] + [('CX', q, outq[j]) for j in range(30) if m >> j & 1] + [('HMR', q)]
            ops += [('CZ', b[i + 42 + 2 * j], b[i + 43 + 2 * j]) for j in range(n)] + [('Z', r) for r in sorted(bits(b[i + 23:i + 40])[0])]; i += 42 + 2 * n
    for j in range(30):
        s, c = bits(b[i + 1 + 17 * j:i + 18 + 17 * j]); ops += [('CX', q, outq[j]) for q in sorted(s)] + ([('X', outq[j])] if c else [])
    ops += [('HMR', first[0]), ('CZ',) + first[1:]] + [('CX', wq[7 * j + 5], wq[7 * j + 6]) for j in reversed(range(5))]; out = []
    for t in ops:
        if out and out[-1] == t and t[0] in ('CX', 'X'): out.pop()
        else: out.append(t)
    return out

