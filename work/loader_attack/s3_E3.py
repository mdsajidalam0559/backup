import sys
from lib import *
from s3_dump import rk
from s3_q import nullspace,rowbasis
k,h0=map(int,sys.argv[1].split(':'))
d=np.load(f's3_parts_{k}.npz'); F=d['F']; Y=d['Y']; NRW=[l for l in range(16) if l not in(7,14)]
ob=[7*j+b for j in range(5) for b in range(1,6)]; Fo=F[:,ob]; Yn=Y[:,NRW][:,1:]
nt=int((Yn.reshape(-1,2,13).any(2).any(1)).sum())
S=Fo[h0:nt]; Eb=rowbasis(S); e=len(Eb)
# coordinates of S in basis Eb
piv=[int(np.nonzero(r)[0][0]) for r in Eb]; Sc=S[:,piv]
assert ((Sc@Eb)%2==S).all()
cnt=[]
for m in range(1,1<<e):
    c=np.array([(m>>i)&1 for i in range(e)],np.uint8); cnt.append(int(((Sc@c)%2==0).sum()))
print('products in E',len(S),'hyperplane incidence hist',np.bincount(cnt))
print('weights of s in E-coords',np.bincount(Sc.sum(1)))
# pair sums: how many triples s_a+s_b=s_c
keys={tuple(r) for r in Sc}; tri=sum(1 for a in range(len(Sc)) for b in range(a) if tuple(Sc[a]^Sc[b]) in keys); print('collinear triples',tri//1, 'expected random', len(Sc)**3/6/1023)
# Y spaces: rank of all y in block, pairwise intersections of Y_s
Yb=Yn[2*h0:2*nt].reshape(-1,2,13)
inter=0
for a in range(len(Yb)):
    for b in range(a):
        if rk(np.vstack([Yb[a],Yb[b]]))<4: inter+=1
print('pairs of products with intersecting Y-planes',inter,'expected random ~',len(Yb)*(len(Yb)-1)/2*9/2**11*... if False else '')
