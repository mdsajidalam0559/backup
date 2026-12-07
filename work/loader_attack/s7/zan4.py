import sys; sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/work/loader_attack/s7")
from dec8 import *
from zan import subspaces2, vec
def coords(Bm, v):
    A = np.vstack([Bm, v]).T; sol = nullspace(A); s = [x for x in sol if x[-1]]; return s[0][:-1]
def reduce_block(S, groups, Psi, b, extra=()):
    info = block_info(S, groups, Psi, b, verbose=False); Phi = info['Phi']; M = S['M']
    prods = list(groups[b]) + list(extra)
    cs = np.array([Phi @ M[n] & 1 for n in prods]); KO = rref(cs)[0]
    qs = np.array([q for n in prods for q in (S['Q1'][n], S['Q2'][n]) if q.any()]); KL = rref(qs)[0]
    pv = []
    for n in prods:
        c = coords(KO, Phi @ M[n] & 1)
        for q in (S['Q1'][n], S['Q2'][n]):
            if q.any(): pv.append(np.kron(c, coords(KL, q)) & 1)
    pv = np.array(pv, np.uint8); V = rref(pv)[0]; Z = nullspace(V)
    return dict(o=len(KO), l=len(KL), V=V, Z=Z, KO=KO, KL=KL, prods=prods)
def lowrank_report(R, top=12):
    o, l, V = R['o'], R['l'], R['V']; Vm = V.reshape(len(V), o, l)
    r1 = Counter()
    for ui in range(1, 2 ** o):
        K = nullspace(np.einsum('o,vol->vl', vec(ui, o), Vm) & 1)
        if len(K): r1[ui] = len(K)
    cnt = {}
    for (a, bb) in subspaces2(o):
        Ma = np.einsum('o,vol->vl', vec(a, o), Vm) & 1; Mb = np.einsum('o,vol->vl', vec(bb, o), Vm) & 1
        d = len(nullspace(np.hstack([Ma, Mb])))
        # rank-1 contributions inside U: from a, b, a^b
        d1 = r1.get(a, 0) + r1.get(bb, 0) + r1.get(a ^ bb, 0)
        if d - d1 > 0: cnt[(a, bb)] = (d, d1)
    print(f'   o={o} l={l} dimV={len(V)} dimZ={len(R["Z"])}; rank-1: {len(r1)} co-outputs, dims {sum(r1.values())}; 2-dim U with genuinely rank-2 elements: {len(cnt)}')
    for (a, bb), (d, d1) in sorted(cnt.items(), key=lambda t: -(t[1][0] - t[1][1]))[:top]:
        print(f'      U=({a:0{o}b},{bb:0{o}b}) dim {d} (rank-1 part {d1})')
    return r1, cnt
if __name__ == '__main__':
    k = int(sys.argv[1]); S = setup(k); groups = [list(x) for x in eval(sys.argv[2])]
    Psi = groups_decomp(S, groups)
    for b in range(len(groups)):
        print('block', b + 1); R = reduce_block(S, groups, Psi, b); lowrank_report(R)
