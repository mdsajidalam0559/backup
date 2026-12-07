"""canon.py -- relabel through unconditional SWAPs (depth 0). Returns logical ops, and the index map."""
import numpy as np, sim
def canon(ops, nq):
    p2l = list(range(nq))  # physical -> logical
    out=[]; idx=[]; d=0
    for i,o in enumerate(ops):
        if o[0]=='PUSH_CONDITION': d+=1
        if o[0]=='POP_CONDITION': d-=1
        if o[0]=='SWAP' and d==0 and o[3] is None:
            a,b=o[1]; p2l[a],p2l[b]=p2l[b],p2l[a]; continue
        out.append([o[0], tuple(p2l[q] for q in o[1]), o[2], o[3], o[4]]); idx.append(i)
    return out, idx, p2l
def busy_logical(ops, nq, busy):
    p2l=list(range(nq)); res=np.zeros(len(ops),np.uint64); d=0
    for i,o in enumerate(ops):
        if o[0]=='PUSH_CONDITION': d+=1
        if o[0]=='POP_CONDITION': d-=1
        if o[0]=='SWAP' and d==0 and o[3] is None:
            a,b=o[1]; p2l[a],p2l[b]=p2l[b],p2l[a]
        v=int(busy[i]); m=0
        for q in range(nq):
            if (v>>q)&1: m|=1<<p2l[q]
        res[i]=m
    return res

def canon_kmx(src, dst):
    h, ops = sim.parse(src); nq = sim.nqubits(h, ops)
    co, idx, p2l = canon(ops, nq)
    # physical p holds logical p2l[p]; we need logical wire p2l[p] content to sit on wire p at end.
    # emit swaps to permute: current location of content c is wire c (logical label); target wire p.
    cur = list(range(nq))   # cur[wire] = content label
    pos = {c: c for c in range(nq)}
    for p in range(nq):
        c = p2l[p]
        if cur[p] != c:
            q = pos[c]
            co.append(['SWAP', (p, q), None, None, None])
            cp, cq = cur[p], cur[q]
            cur[p], cur[q] = cq, cp
            pos[cq], pos[cp] = p, q
    sim.write_kmx(dst, h, co)
    return idx

if __name__ == '__main__':
    import sys
    canon_kmx(sys.argv[1], sys.argv[2])
