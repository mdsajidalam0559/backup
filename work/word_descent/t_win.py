import sys, pickle, numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/word_descent')
from emit30 import read_loader, word_bits, BANK, LOW
from win0 import span_info
from lin0 import gf2_solve
sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/solver"); from gf import rank
L = pickle.load(open('gp30_desc.pkl', 'rb'))
ST = '/home/sajid/Work/google_quantum_ai/work/v24/stage/dfthcsos'
W = np.load(ST + '/submission.npz')['angle_words'].astype(np.int64)
for k in [1, 5, 7, 11]:
    hdr, ops, sel, wq = read_loader(f'{ST}/angle_k_{k}.kmb')
    rel, finvals, finq, fin = span_info(L[k], sel, wq, word_bits(W, k - 1))
    cols = np.array([v for (_, _, v) in rel] + [finvals[q] for q in finq] + [np.ones(1219, bool)], np.uint8)
    # bank-only functions in span?  test each single-bank indicator and each low monomial
    r0 = rank(cols)
    nb = sum(rank(np.vstack([cols, (BANK == h)[None].astype(np.uint8)])) == r0 for h in range(77))
    lowok = [l for l in range(16) if rank(np.vstack([cols, (LOW == l)[None].astype(np.uint8)])) == r0]
    print(k, 'releases', len(rel), 'final qubits', len(finq), 'rank', r0, 'single-bank indicators in span', nb, 'low indicators', lowok)
print('--- bank-space intersection dims')
ind = np.array([(BANK == h) for h in range(77)], np.uint8)
lowsp = np.array([(LOW == l) for l in range(16)], np.uint8)
for k in [1, 5, 7, 11]:
    hdr, ops, sel, wq = read_loader(f'{ST}/angle_k_{k}.kmb')
    rel, finvals, finq, fin = span_info(L[k], sel, wq, word_bits(W, k - 1))
    cols = np.array([v for (_, _, v) in rel] + [finvals[q] for q in finq] + [np.ones(1219, bool)], np.uint8)
    r0 = rank(cols)
    sep = np.vstack([ind, lowsp])
    print(k, 'dim span∩bank', r0 + 77 - rank(np.vstack([cols, ind])), 'dim span∩(bank+low)', r0 + rank(sep) - rank(np.vstack([cols, sep])))
