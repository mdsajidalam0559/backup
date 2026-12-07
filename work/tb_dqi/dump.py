"""dump.py A B [file]: print ops [A,B) as kmx-like text with op index."""
import kmb, numpy as np, sys
NM = kmb.NAMES
def opener(path='../tb_bundle/final/dqi.kmb'):
    return kmb.read(path)
def start_idx(k, a):
    o = k.ops[:a]
    nq = (o & 0x30) >> 4
    base = o & 0x7F
    i3 = int(np.count_nonzero(nq == 3)); i2 = int(np.count_nonzero(nq == 2)); i1 = int(np.count_nonzero(nq == 1))
    ib = int(np.count_nonzero((base >= 0x40) & (base <= 0x42) | (base == 0x50)))
    ic = int(np.count_nonzero(o & 0x80))
    tg = int(np.count_nonzero(o == 0x06))
    return [i3, i2, i1, ib, ic, tg]
def gen(k, a, b):
    i3, i2, i1, ib, ic, tg = start_idx(k, a)
    M = kmb.ID_MASK
    for p in range(a, b):
        op = int(k.ops[p])
        if op == 0x81:
            yield p, 'PUSH_CONDITION', (), int(k.cond[ic] & M); ic += 1; continue
        base = op & 0x7F; nq = (op & 0x30) >> 4
        args = []
        if nq == 3: args = [('q', int(k.q3[j][i3] & M)) for j in range(3)]; i3 += 1
        elif nq == 2: args = [('q', int(k.q2[j][i2] & M)) for j in range(2)]; i2 += 1
        elif nq == 1: args = [('q', int(k.q1[i1] & M))]; i1 += 1
        if 0x40 <= base <= 0x42 or base == 0x50: args.append(('b', int(k.bit_t[ib] & M))); ib += 1
        c = None
        if op & 0x80: c = int(k.cond[ic] & M); ic += 1
        name = NM.get(base, hex(base))
        if base == 0x06: args = [('t', k.tags[tg])]; tg += 1
        yield p, name, tuple(args), c
def fmt(p, name, args, c):
    s = f'{p:>9} {name} ' + ' '.join(f'{t}{v}' if t != 't' else v for t, v in args)
    if c is not None: s += f' if b{c}'
    return s
if __name__ == '__main__':
    k = opener(sys.argv[3] if len(sys.argv) > 3 else '../tb_bundle/final/dqi.kmb')
    for r in gen(k, int(sys.argv[1]), int(sys.argv[2])): print(fmt(*r))
