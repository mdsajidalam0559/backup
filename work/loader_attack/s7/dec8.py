# block decomposition with explicit product groups
import sys; sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/work/loader_attack/s7")
from blk4 import *
from collections import Counter
def complete(base, cand):
    out = []; base = base.copy()
    for v in cand:
        if rank(np.vstack([base, v])) > rank(base): base = np.vstack([base, v]); out.append(v)
    return np.array(out, np.uint8), base
def groups_decomp(S, groups):
    M = S['M']; nP = len(M)
    later = lambda g: [n for gg in groups[g + 1:] for n in gg]
    Psi = []; base = np.zeros((0, 25), np.uint8)
    for g in range(len(groups)):
        L = later(g)
        A = nullspace(M[L]) if L else np.eye(25, dtype=np.uint8)
        P, base = complete(base, A)
        Psi.append(P)
    return Psi
def block_info(S, groups, Psi, b, verbose=True):
    T = S['T']; M = S['M']; Phi = Psi[b]; no = len(Phi)
    Tb = np.einsum('ao,ohl->ahl', Phi, T) & 1; R = Tb.copy()
    for g in range(b):
        for n in groups[g]: R ^= contrib(S, n, Phi)
    pv = []
    for n in groups[b]:
        c = Phi @ M[n] & 1
        for q in (S['Q1'][n], S['Q2'][n]):
            if q.any() and c.any(): pv.append(np.kron(c, q) & 1)
    # products outside group touching these outputs (later groups shouldn't)
    stray = [n for gg in groups[b + 1:] for n in gg if (Phi @ M[n] & 1).any()]
    pv = np.array(pv, np.uint8).reshape(-1, no * 13); V = rref(pv)[0]
    Cv = R.transpose(1, 0, 2).reshape(76, -1)
    okC = rank(np.vstack([V, Cv])) == len(V)
    Vm = V.reshape(len(V), no, 13)
    lowspan = rank(Vm.reshape(-1, 13)); outspan = rank(Vm.transpose(0, 2, 1).reshape(-1, no))
    Ck = nullspace(Cv.reshape(76, no, 13).transpose(0, 2, 1).reshape(-1, no))
    if verbose:
        print(f'  block {b+1}: functionals {no} (C-kernel {len(Ck)}), products {len(groups[b])}, pair vecs {len(pv)}, dimV {len(V)}, dimC {rank(Cv)}, C in V {okC}, low span of V {lowspan}, out span {outspan}, stray later products {len(stray)}')
    return dict(Phi=Phi, R=R, V=V, pv=pv, no=no, lowspan=lowspan)
if __name__ == '__main__':
    k = int(sys.argv[1]); S = setup(k)
    g = eval(sys.argv[2])   # e.g. "[range(0,44),range(44,85),range(85,128)]"
    groups = [list(x) for x in g]
    Psi = groups_decomp(S, groups)
    for b in range(len(groups)): block_info(S, groups, Psi, b)
