import sys; sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/work/loader_attack/s7")
from dec8 import *
import pickle
def auto_groups(S, nb=3):
    """greedy block detection: products in order; boundaries where suffix fan-out rank drops by the block width"""
    M = S['M']; nP = len(M)
    kinds = ['tail' if not (S['Q1'][n].any() or S['Q2'][n].any()) else ('half' if not (S['Q1'][n].any() and S['Q2'][n].any()) else 'reg') for n in range(nP)]
    return kinds
if __name__ == '__main__':
    which = sys.argv[1]; k = int(sys.argv[2])
    if which == 'v17':
        P = pickle.load(open('/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/gp17_desc.pkl', 'rb'))[k]
        W = words('/home/sajid/Work/google_quantum_ai/external/r13_goodpjw2008/unz/dfthcsos/submission.npz')
    else:
        P = gp_desc()[k]; W = words()
    S = setup(k, W, P); kinds = auto_groups(S)
    print('kinds:', ''.join({'reg': '.', 'half': 'h', 'tail': 't'}[x] for x in kinds))
    groups = [list(x) for x in eval(sys.argv[3])]
    Psi = groups_decomp(S, groups)
    for b in range(len(groups)): block_info(S, groups, Psi, b)
