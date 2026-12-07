# analyze Z = ann(V_b) for each block: low-rank elements via output subspaces
import sys; sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/work/loader_attack/s7")
from blk4 import *
import itertools
def eff_basis(Phi, Cv):
    """return (Phi_eff, ker): functionals combos; Cv: 76 x no x 13 target"""
    no = len(Phi)
    ker = nullspace(Cv.transpose(0, 2, 1).reshape(-1, no))
    return ker
def subspaces2(o):
    """all 2-dim subspaces of F^o as pairs of int vectors (canonical: reduced)"""
    seen = set(); out = []
    for a in range(1, 2 ** o):
        for b in range(a + 1, 2 ** o):
            c = a ^ b
            key = min(a, b, c), sorted((a, b, c))[1]
            if key in seen: continue
            seen.add(key); out.append(key)
    return out
def vec(i, o): return np.array([(i >> t) & 1 for t in range(o)], np.uint8)
def zstats(k, b, maxo=9):
    S, B, res = spaces(k); r = res[b]; Phi = r['Phi']; no = len(Phi)
    pv = r['pv']; V = rref(pv)[0]; Z = nullspace(V)      # Z: functionals on no*13 (o-major)
    Cv = r['R'].transpose(1, 0, 2).reshape(76, -1)
    print(f'k{k} block{b}: outputs {no}, dimV {len(V)}, dimZ {len(Z)}, Z perp C: {not (Z @ Cv.T & 1).any()}')
    ker = eff_basis(Phi, r['R'].transpose(1, 0, 2))
    print('   output combos killing C:', [''.join(map(str, x)) for x in ker])
    # rank-1 elements u (x) x in Z: for each u (output vector), {x: u(x)x in Z}
    Zm = Z.reshape(len(Z), no, 13)
    r1 = []
    for ui in range(1, 2 ** no):
        u = vec(ui, no)
        # u (x) x in Z  <=>  x in span... Z is a subspace; element u(x)x as vector; membership: V . (u(x)x) = 0
        Vm = V.reshape(len(V), no, 13); Mx = np.einsum('o,vol->vl', u, Vm) & 1    # condition Mx x = 0
        K = nullspace(Mx)
        if len(K): r1.append((ui, len(K)))
    print('   rank-1 elements: #u with nonzero x-space', len(r1), 'total dims', sum(d for _, d in r1))
    # rank-2 with output space U = span(a, b): elements a(x)x1 + b(x)x2 in Z: condition on (x1, x2) in F^26
    Vm = V.reshape(len(V), no, 13); cnt = {}
    for (a, bb) in subspaces2(no):
        ua, ub = vec(a, no), vec(bb, no)
        Ma = np.einsum('o,vol->vl', ua, Vm) & 1; Mb = np.einsum('o,vol->vl', ub, Vm) & 1
        K = nullspace(np.hstack([Ma, Mb]))
        # subtract rank-1 contributions: elements with x2=0 or x1=0 or along a+b
        d = len(K)
        if d: cnt[(a, bb)] = d
    big = sorted(cnt.items(), key=lambda t: -t[1])[:15]
    print('   2-dim output spaces U with dim(Z cap U(x)F^13):', [(f'{a:0{no}b}', f'{bb:0{no}b}', d) for (a, bb), d in big])
    return S, B, res, Z, V
if __name__ == '__main__':
    k = int(sys.argv[1])
    for b in map(int, sys.argv[2:]): zstats(k, b)
