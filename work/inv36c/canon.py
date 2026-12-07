"""canon.py -- relabel through unconditional depth-0 SWAPs (logical wires). canon(ops)->(cops, idx, p2l)."""
import sys
from sim75 import parse, write_kmx


def canon(ops, nq=37):
    p2l = list(range(nq))
    out, idx, d = [], [], 0
    for i, o in enumerate(ops):
        if o[0] == 'PUSH_CONDITION':
            d += 1
        if o[0] == 'POP_CONDITION':
            d -= 1
        if o[0] == 'SWAP' and d == 0 and o[3] is None:
            a, b = o[1]
            p2l[a], p2l[b] = p2l[b], p2l[a]
            continue
        out.append([o[0], tuple(p2l[q] for q in o[1]), o[2], o[3], o[4]])
        idx.append(i)
    return out, idx, p2l


def canon_kmx(src, dst, nq=37):
    h, ops = parse(src)
    co, idx, p2l = canon(ops, nq)
    cur = list(range(nq))
    pos = {c: c for c in range(nq)}
    for p in range(nq):
        c = p2l[p]
        if cur[p] != c:
            q = pos[c]
            co.append(['SWAP', (p, q), None, None, None])
            cp, cq = cur[p], cur[q]
            cur[p], cur[q] = cq, cp
            pos[cq], pos[cp] = p, q
    write_kmx(dst, h, co)
    return idx


if __name__ == '__main__':
    canon_kmx(sys.argv[1], sys.argv[2])
