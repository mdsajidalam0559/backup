import sys, io, pickle, hashlib, numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/word_descent')
from emit30 import *
L = pickle.load(open('gp30_desc.pkl', 'rb'))
ST = '/home/sajid/Work/google_quantum_ai/work/v24/stage/dfthcsos'
FMT = {'CX': 'CX q%d q%d', 'X': 'X q%d', 'CCX': 'CCX q%d q%d q%d', 'HMR': 'HMR q%d b0', 'CZ': 'CZ q%d q%d if b0', 'Z': 'Z q%d if b0'}
for k in [2, 3, 4, 6, 8, 9, 10, 12, 13, 14, 1, 5, 7, 11]:
    hdr, ops, sel, wq = read_loader(f'{ST}/angle_k_{k}.kmb')
    new = build_window(L[k], wq) if isinstance(L[k], bytes) else build_loader(L[k], sel, wq)
    b = io.BytesIO()
    km.Circuit.from_file(io.BytesIO(('\n'.join(hdr + [FMT[t[0]] % t[1:] for t in new]) + '\n').encode()), format='kmx').to_file(b, format='kmb')
    same = b.getvalue() == open(f'{ST}/angle_k_{k}.kmb', 'rb').read()
    print(k, 'ops equal', [tuple(t) for t in new] == ops, 'kmb bytes equal', same, len(ops))
