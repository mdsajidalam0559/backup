import sys,os; sys.path.insert(0,'/home/sajid/Work/google_quantum_ai/work/loader_attack')
from lib import *
H='/home/sajid/Work/google_quantum_ai/work/loader_attack/s5'
k=int(sys.argv[1]); z=np.load(f'{H}/x_{k}.npz')
def gf2rank(M):
    M=M.copy().astype(np.uint8); r=0
    rows,cols=M.shape
    for c in range(cols):
        p=np.nonzero(M[r:,c])[0]
        if len(p)==0: continue
        p=p[0]+r; M[[r,p]]=M[[p,r]]
        nz=np.nonzero(M[:,c])[0]; nz=nz[nz!=r]
        M[nz]^=M[r]; r+=1
        if r==rows: break
    return r
def mixed(f):
    M=f[:152*8].reshape(152,8).T.astype(np.uint8)  # l x h
    Mm=M[1:,1:]^M[0:1,1:]^M[1:,0:1]^M[0,0]
    return gf2rank(Mm)
tg=z['tgt']; isw=(tg>=11)&(tg<46)
from collections import Counter
cx=Counter(); cy=Counter(); cp=Counter()
for n in np.nonzero(isw)[0]:
    cx[mixed(z['X'][n])]+=1; cy[mixed(z['Y'][n])]+=1; cp[mixed(z['X'][n]&z['Y'][n])]+=1
print('leaf X mixed ranks',sorted(cx.items()),'Y',sorted(cy.items()),'prod',sorted(cp.items()))
print('cache X/Y mixed', Counter(mixed(z['X'][n])+mixed(z['Y'][n]) for n in np.nonzero(~isw)[0]))
