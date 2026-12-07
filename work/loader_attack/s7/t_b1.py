import sys; sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/work/loader_attack/s7")
from blk4 import *
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
k = int(sys.argv[1]); S, B, res = spaces(k); r = res[1]; Phi = r['Phi']
# reduce Phi to effective outputs: drop functional combos that annihilate C (relation)
Cv = r['R'].transpose(1, 0, 2).reshape(76, len(Phi), 13)
ker = nullspace(Cv.transpose(0, 2, 1).reshape(-1, len(Phi)))   # output functionals combos killing C
# choose basis of effective outputs: quotient. Simplest: pick coords: project C onto complement
no = len(Phi); E = []
basis = ker.copy() if len(ker) else np.zeros((0, no), np.uint8)
for i in range(no):
    v = np.zeros(no, np.uint8); v[i] = 1
    if rank(np.vstack([basis, v])) > rank(basis): basis = np.vstack([basis, v]); E.append(i)
# C in coordinates E (effective outputs): since ker combos vanish, restricting to coords E loses nothing?
C = Cv[:, E, :].reshape(76, -1); ne = len(E); dimC = rank(C)
annC = nullspace(C)      # functionals on ne*13
print('eff outputs', ne, 'dimC', dimC, 'dim ann', len(annC))
for a in range(len(annC) - 1, 3, -1):
    best = None
    for trial in range(5):
        G = rng.integers(0, 2, (a, len(annC))).astype(np.uint8)
        A = G @ annC & 1
        if rank(A) < a: continue
        Am = A.reshape(a, ne, 13)
        # candidates: for each c, kernel K_c of M_c (a x 13)
        cand = []
        for ci in range(1, 2 ** ne):
            c = np.array([(ci >> i) & 1 for i in range(ne)], np.uint8)
            Mc = np.einsum('o,aol->al', c, Am) & 1
            K = nullspace(Mc)
            if len(K) >= 2: cand.append((c, K))
        # greedy: pick products (c, plane in K_c) adding 2 new dims
        span = np.zeros((0, ne * 13), np.uint8); n = 0
        progress = True
        while progress:
            progress = False
            for c, K in cand:
                vecs = [np.kron(c, y) & 1 for y in K]
                R0 = rank(span); Rk = rank(np.vstack([span] + [v[None] for v in vecs]))
                if Rk - R0 >= 2:
                    # choose a plane adding 2: take two vectors greedily
                    chosen = []
                    for v in vecs:
                        if rank(np.vstack([span] + chosen + [v[None]])) > rank(np.vstack([span] + chosen)): chosen.append(v[None])
                        if len(chosen) == 2: break
                    span = np.vstack([span] + chosen); n += 1; progress = True
        Vd = ne * 13 - a
        print(f'a={a} dimV={Vd} ncand={len(cand)} greedy products={n} span={rank(span)} contains C: {rank(np.vstack([span, C])) == rank(span)}')
        break
