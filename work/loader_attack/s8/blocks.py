import sys, pickle, numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7'); sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/solver')
from lib7 import *
from spc import extract
from gf import rank, nullspace
V22 = '/home/sajid/Work/google_quantum_ai/work/v22/stage/dfthcsos/submission.npz'
Z = load_npz(V22); W = Z['angle_words'].astype(np.int64)
L = pickle.load(open('/home/sajid/Work/google_quantum_ai/work/loader_attack/s8/gp29_desc.pkl', 'rb'))
def target(E):
    norm = E['norm']; l0 = E['l0']; nl = [l for l in norm if l != l0]
    D = E['D'].astype(np.int64); X = np.zeros((30, 77, 16), np.int64); X[:, BANK, LOW] = D
    T = np.zeros((30, 76, 13), np.uint8)
    for i, l in enumerate(nl): T[:, :, i] = (X[:, :76, l] ^ X[:, :76, l0] ^ X[:, 0:1, l] ^ X[:, 0:1, l0]) & 1
    return T, nl
def decomp(k, verbose=True):
    P = L[k]; E = extract(P, W, k); T, nl = target(E); prods = E['prods']; nP = len(prods)
    M = np.array([p['m'] for p in prods], np.uint8)
    regs = [n for n in range(nP) if prods[n]['kind'] != 'tail']
    # rank profile over the reg/half order
    prof = [rank(M[regs[i:]]) for i in range(len(regs))]
    # boundaries: drops of the 'ann' dimension; find i where rank(M[regs[i:]]) changes level
    return E, T, nl, M, regs, prof
if __name__ == '__main__':
    for k in map(int, sys.argv[1:]):
        E, T, nl, M, regs, prof = decomp(k)
        ch = [(i, regs[i], prof[i]) for i in range(len(prof)) if i == 0 or prof[i] != prof[i - 1]]
        print(k, 'nP', len(M), 'rank(M all)', rank(M), 'profile changes:', ch[:6], '...', ch[-25:])
