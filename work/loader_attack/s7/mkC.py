# extract block targets (C in reduced coordinates) from goodpjw solutions -> npz for solver tests
import sys; sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/work/loader_attack/s7")
from zan4 import *
from gf_shim import solve
def block_C(S, groups, Psi, b):
    R = reduce_block(S, groups, Psi, b); info = block_info(S, groups, Psi, b, verbose=False)
    Rm = info['R']                      # no x 76 x 13 in Phi coords
    Phi = info['Phi']; KO, KL = R['KO'], R['KL']
    # C vectors per bank in (KO-coords) x (KL-coords): need Rm rows expressed: Rm[:, h, :] = sum_i a_i KO_i ... KO spans c-space (Phi coords)
    # outputs: C lives in F^no (x) span(KL); express output side in a basis dual to KO? Use coordinates where c = sum coords*KO.
    # pairing must match V coords: V vectors were kron(coords(KO,c), coords(KL,q)). The target R_h = sum_n c_n (x) P_n(h) => same coords map.
    no = len(Phi); C = []
    for h in range(76):
        X = Rm[:, h, :]                 # no x 13 = sum over products c (x) p
        # write X = KO^T A KL  with A (o x l) : solve via least squares over GF2
        # columns: X = sum_{i,j} A_ij KO_i^T KL_j
        basis = np.array([np.kron(KO[i], KL[j]) & 1 for i in range(len(KO)) for j in range(len(KL))])
        a = solve(basis.T, X.reshape(-1))
        assert a is not None, 'target not in KO (x) KL'
        C.append(a)
    C = np.array(C, np.uint8)
    return C, R
if __name__ == '__main__':
    sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/solver')
    from gf import solve
    import zan4; zan4.solve = solve
    k = int(sys.argv[1]); S = setup(k); groups = [list(x) for x in eval(sys.argv[2])]; Psi = groups_decomp(S, groups)
    out = {}
    for b in range(len(groups)):
        C, R = block_C(S, groups, Psi, b)
        out[f'C{b+1}'] = C; out[f'o{b+1}'] = R['o']; out[f'l{b+1}'] = R['l']; out[f'V{b+1}'] = R['V']
        print('block', b + 1, 'C', C.shape, 'rank', rank(C), 'o,l', R['o'], R['l'], 'dimV', len(R['V']), 'C in V', rank(np.vstack([R['V'], C])) == len(R['V']))
    np.savez_compressed(f'/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/solver/C_k{k}.npz', **out)
