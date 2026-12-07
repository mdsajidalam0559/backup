import sys; sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/work/loader_attack/s7")
from zan4 import *
def mc_stats(R):
    o, l, Z = R['o'], R['l'], R['Z']; Zm = Z.reshape(len(Z), o, l)
    dist = Counter(); good = []
    for ci in range(1, 2 ** o):
        Mc = np.einsum('o,zol->zl', vec(ci, o), Zm) & 1; kd = l - rank(Mc)
        dist[kd] += 1
        if kd >= 2: good.append((ci, kd))
    return dist, good
if __name__ == '__main__':
    k = int(sys.argv[1]); S = setup(k); groups = [list(x) for x in eval(sys.argv[2])]
    Psi = groups_decomp(S, groups)
    for b in range(len(groups)):
        R = reduce_block(S, groups, Psi, b); dist, good = mc_stats(R)
        # products' c in reduced coords
        Phi = Psi[b]; pcs = Counter()
        for n in R['prods']:
            c = coords(R['KO'], Phi @ S['M'][n] & 1); pcs[int(sum(int(x) << i for i, x in enumerate(c)))] += 1
        print(f'block {b+1}: kernel-dim distribution over c: {sorted(dist.items())}; products: {len(R["prods"])} using {len(pcs)} distinct c; max reuse {max(pcs.values())}')
        print('    kernel dims of used c:', sorted(Counter(dict(good).get(c, 0) for c in pcs).items()))
