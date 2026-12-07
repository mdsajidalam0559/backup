import pickle, numpy as np, decode9 as d
from collections import Counter
L = pickle.load(open('desc44.pkl', 'rb'))
LOW, BANK = d.LOW, d.BANK
for k in sorted(L):
    P = L[k]; F = P['F'].astype(np.uint8)
    U = (P['U'] @ F) & 1; V = (P['V'] @ F) & 1; prod = U & V
    spec = np.isin(LOW, P['cols'])
    nrm = ~spec
    onlyspec = [n for n in range(len(prod)) if not (prod[n] & nrm).any()]
    # products whose normal-column part is pure-bank (no low dependence) vs mixed
    def lowdep(f):
        G = f[:76 * 16].reshape(76, 16)[:, [l for l in range(16) if l not in P['cols']]]
        return (G != G[:, :1]).any()
    mixedn = [n for n in range(len(prod)) if n not in onlyspec and lowdep(prod[n])]
    # how many products use the fully-mixed features
    mixfeat = [i for i, kd in enumerate(P['kinds']) if kd == 'mixed']
    base = 17
    usesmix = sum(1 for n in range(len(prod)) if (P['U'][n][[base + i for i in mixfeat]].any() or P['V'][n][[base + i for i in mixfeat]].any()))
    print(f"k{k}: products {len(prod)} | special-only {len(onlyspec)} | normal low-dependent {len(mixedn)} | normal bank-only {len(prod)-len(onlyspec)-len(mixedn)} | use mixed feats {usesmix}")
