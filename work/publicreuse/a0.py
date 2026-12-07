import numpy as np, lib, time
from lib import *
Ms,ev,V=load_M()
U,W=load_public(); U=normalize(U); R,B,C=W.shape
print('shape',R,B,C,'err',1e3*err(factors(U,W),Ms),'|M|',np.linalg.norm(Ms))
A=amat(U)  # R,B,P
Fs=[A[r].T@W[r] for r in range(R)]
X=[F@F.T for F in Fs]
print('group norms',[round(float(np.linalg.norm(x)),3) for x in X])
print('group trace',[round(float(np.trace(x)),3) for x in X])
# vector mass
m=(W**2).sum(2)
print('row mass quantiles per group'); 
for r in range(R): print(r,np.round(np.quantile(m[r],[0,.1,.25,.5,.75,.9,1]),5))
# effective rank of A_r, and K_r spectrum
for r in range(R):
    s=np.linalg.svd(A[r],compute_uv=False)
    k=np.linalg.eigvalsh(Fs[r].T@Fs[r])[::-1]
    print(r,'sv A min/max',s[-1],s[0],'#sv<1e-2',(s<1e-2).sum(),'#<0.1',(s<0.1).sum(),'K eig top/bot',k[0],k[-1])
# cross-group vector matches
Uf=U.reshape(-1,N); G=(Uf@Uf.T)**2
grp=np.repeat(np.arange(R),B)
np.fill_diagonal(G,0)
for th in [0.999,0.99,0.95,0.9]:
    ii,jj=np.where(np.triu(G)>th)
    same=(grp[ii]==grp[jj]).sum()
    print('pairs cos^2>',th,len(ii),'same-group',same)
# for each vector, best match in each other group
best=np.zeros((R,R))
for r in range(R):
    for s in range(R):
        if r==s: continue
        g=G[grp==r][:,grp==s]
        best[r,s]=(g.max(1)>0.9).mean()
print('frac of vectors in r with cos^2>0.9 match in s'); print(np.round(best,2))
# participation and type
pr=1/(Uf**4).sum(1)
print('participation quantiles',np.quantile(pr,[.1,.25,.5,.75,.9]))
print('n vectors with max comp^2>0.9 per group',[(U[r]**2).max(1).__gt__(0.9).sum() for r in range(R)])
# orbitals covered by "single-orbital" vectors per group
for r in range(R):
    dom=np.argmax(U[r]**2,1); big=(U[r]**2).max(1)>0.8
    print(r,'distinct orbitals among near-single vectors',len(set(dom[big])),'of',big.sum())
# pooled subspace: projection bounds
def projerr(Asub):
    Q=np.linalg.svd(Asub.T,full_matrices=False)
    keep=Q[1]>1e-8*Q[1][0]; Q=Q[0][:,keep]
    T=Q.T@Ms@Q
    return 1e3*np.sqrt(max(np.sum(Ms*Ms)-np.sum(T*T),0)),Q.shape[1]
print('all 1144 full-K bound',projerr(A.reshape(-1,P)))
for r in range(R): print('group',r,'alone full-K',projerr(A[r]))
# pooled numerical rank for each pair
for r in range(R):
    row=[]
    for s in range(r+1,R):
        sv=np.linalg.svd(np.concatenate([A[r],A[s]]),compute_uv=False)
        row.append(((sv<0.05).sum(),(sv<0.2).sum()))
    print('pair sv<0.05,<0.2',r,row)
# how much of X_r lies in span of A_s
for r in range(R):
    row=[]
    for s in range(R):
        Q=np.linalg.qr(A[s].T)[0]
        row.append(np.linalg.norm(Q.T@Fs[r])**2/np.linalg.norm(Fs[r])**2)
    print('frac of F_r energy in span A_s',r,np.round(row,2))
