import numpy as np, sys, time
"""Session 5 core: GF(2) helpers + restart-loader leaf problem data."""
import numpy as np, sys



def rref(M):
    """GF(2) row reduce (uint8). returns (R, pivots)"""
    M=(np.array(M,dtype=np.uint8)&1).copy(); r=0; piv=[]
    R,Cn=M.shape
    for c in range(Cn):
        if r==R: break
        p=np.nonzero(M[r:,c])[0]
        if len(p)==0: continue
        p=p[0]+r
        if p!=r: M[[r,p]]=M[[p,r]]
        nz=np.nonzero(M[:,c])[0]; nz=nz[nz!=r]
        if len(nz): M[nz]^=M[r]
        piv.append(c); r+=1
    return M[:r], piv
def nullspace(M):
    """basis of {x: M x = 0}"""
    M=np.array(M,dtype=np.uint8)
    n=M.shape[1]
    R,piv=rref(M)
    free=[c for c in range(n) if c not in set(piv)]
    out=np.zeros((len(free),n),np.uint8)
    for i,f in enumerate(free):
        out[i,f]=1
        for r,p in enumerate(piv):
            if R[r,f]: out[i,p]=1
    return out
def rank(M): return len(rref(M)[1]) if np.size(M) else 0

YS=np.array([[(v>>i)&1 for i in range(7)] for v in range(128)],np.uint8)  # y vectors, index = int
def planes():
    P=[]
    for a in range(1,128):
        for b in range(a+1,128):
            c=a^b
            if c>b: P.append((a,b))
    return P
PLANES=planes()   # 2667, canonical (a<b<a^b)

class Problem:
    def __init__(self,k,T=None):
        self.k=k
        self.T=T
        U=self.T.reshape(210,-1)                  # 210 x 151
        R,_=rref(U.T); self.Cb=R                  # basis of C (rows)
        self.dimC=len(R)
        self.Psi=nullspace(self.Cb)               # 59 x 210 : functionals vanishing on C
def piece(s,y):
    return np.kron(np.asarray(s,np.uint8),np.asarray(y,np.uint8))

"""vectorized candidate generation for greedy.State"""

PL_ID=-np.ones((128,128),np.int32)
for i,(a,b) in enumerate(PLANES): 
    c=a^b
    for x,y in ((a,b),(b,a),(a,c),(c,a),(b,c),(c,b)): PL_ID[x,y]=i
def candidates_np(G, maxk=12, topd=300, prods=()):
    """returns (d0: list of (s,a,b) with d=0 , dlist: dict d-> list of (s,a,b)) for the topd most-voted d"""
    m=len(G); G3=G.reshape(m,30,7).astype(np.int64)
    w=(np.uint64(1)<<np.arange(m,dtype=np.uint64))
    allD=[];allS=[];allP=[]; Sstore=[]
    off=0
    for y in range(1,128):
        Gy=(G3@YS[y].astype(np.int64))&1
        K=nullspace(Gy)
        if len(K)==0: continue
        E=[s for s,a,b in prods if y in (a,b,a^b)]
        ne=0
        if E:
            Eb,_=rref(np.array(E)); ne=len(Eb)
            # complement of span(E) inside K
            comp=[]; B=Eb
            for v in K:
                M=np.vstack([B,v[None]]); 
                if rank(M)>len(B): B,_=rref(M); comp.append(v)
            K=np.vstack([Eb]+([np.array(comp)] if comp else [])) if comp else Eb
        if len(K)-ne==0: continue
        if len(K)>maxk:
            ne2=max(0,maxk-(len(K)-ne)); K=np.vstack([K[:ne][:ne2],K[ne:][:maxk]]); ne=min(ne,ne2)
        k=len(K); idx=np.arange(1,1<<k); idx=idx[(idx>>ne)!=0]
        S=((((idx[:,None]>>np.arange(k))&1).astype(np.int64))@K)&1
        H=np.einsum('mol,so->sml',G3,S)&1
        D=(H@YS[1:].T.astype(np.int64))&1
        Dk=(D.astype(np.uint64)*w[None,:,None]).sum(1)          # ns x 127
        yp=np.arange(1,128)
        keep=(yp!=y)&(yp<(yp^y))                                  # one rep per plane
        Dk=Dk[:,keep]; pid=PL_ID[y,yp[keep]]
        ns=len(S)
        allD.append(Dk.ravel()); allS.append(np.repeat(np.arange(ns)+off,keep.sum())); allP.append(np.tile(pid,ns))
        Sstore.append(S.astype(np.uint8)); off+=ns
    if not allD: return [],{}
    D=np.concatenate(allD); Si=np.concatenate(allS); Pi=np.concatenate(allP); S=np.vstack(Sstore)
    # dedupe (s, plane): s vectors may repeat across y -> canonical s key
    skey=np.packbits(S,axis=1).view(np.uint8)
    sk=np.array([int.from_bytes(r.tobytes(),'big') for r in skey],dtype=object)
    uniq={}
    for i,v in enumerate(sk): uniq.setdefault(v,i)
    canon=np.array([uniq[v] for v in sk])
    Si=canon[Si]
    key=Si.astype(np.int64)*4096+Pi
    _,first=np.unique(np.stack([D.astype(np.int64)*0+key, D.view(np.int64)]),axis=1,return_index=True)
    D=D[first];Si=Si[first];Pi=Pi[first]
    o=np.argsort(D,kind='stable'); D=D[o];Si=Si[o];Pi=Pi[o]
    vals,start,cnt=np.unique(D,return_index=True,return_counts=True)
    def lst(i):
        sl=slice(start[i],start[i]+cnt[i])
        return [(S[s],PLANES[p][0],PLANES[p][1]) for s,p in zip(Si[sl],Pi[sl])]
    d0=lst(0) if vals[0]==0 else []
    c2=cnt.copy(); 
    if vals[0]==0: c2[0]=0
    order=[i for i in np.argsort(-c2)[:topd] if c2[i]>0]
    return d0,{int(vals[i]):lst(i) for i in order}

"""Voting greedy for the restart leaf problem: grow W (in Q=F^210/C) one direction at a time,
always the direction that admits the most new products. Usage: greedy.py K seed nseed"""

import time
from collections import defaultdict


def span_all(K):
    """all nonzero combos of rows of K (k x n) -> (2^k-1, n)"""
    k=len(K)
    if k==0: return np.zeros((0,K.shape[1] if K.ndim==2 else 30),np.uint8)
    idx=np.arange(1,1<<k)
    C=((idx[:,None]>>np.arange(k))&1).astype(np.uint8)
    return (C@K)&1

class State:
    def __init__(self,P,rng):
        self.P=P; self.rng=rng
        self.G=P.Psi.copy()            # functionals vanishing on C + lift(W)
        self.pieces=[]; self.prods=[]  # prods: (s, ya, yb)
        self.PB=np.zeros((0,210),np.uint8)  # rref basis of pieces
    @property
    def m(self): return len(self.G)
    def add_dir(self,d):
        """d: int bitmask over current G rows -> restrict G to functionals vanishing on d"""
        rows=[i for i in range(self.m) if d>>i&1]
        i=rows[0]; G=self.G.copy()
        for j in rows[1:]: G[j]^=G[i]
        self.G=np.delete(G,i,0)
    def indep(self,s,a,b):
        v=np.array([piece(s,YS[a]),piece(s,YS[b])])
        M=np.vstack([self.PB,v]); r=rank(M)
        return r==len(self.PB)+2
    def add_prod(self,s,a,b):
        v=np.array([piece(s,YS[a]),piece(s,YS[b])])
        self.PB,_=rref(np.vstack([self.PB,v]))
        self.NPB=nullspace(self.PB)
        self.prods.append((np.array(s,np.uint8),a,b))
        # restrict G to vanish on the images (they are already in W if called correctly)
        for y in (a,b):
            g=(self.G.reshape(self.m,30,7)@YS[y]&1)@s&1
            d=int(sum(int(x)<<i for i,x in enumerate(g)))
            if d: self.add_dir(d)
    def reduce(self,V):
        V=V.copy()
        if len(self.PB)==0: return V
        piv=[int(np.nonzero(r)[0][0]) for r in self.PB]
        for r,p in zip(self.PB,piv):
            mk=V[:,p]==1
            if mk.any(): V[mk]^=r
        return V
    def gain(self,cands):
        """greedy independent products among cands (list of (s,a,b)) -> list"""
        if not cands: return []
        Vs=np.array([np.concatenate([piece(s,YS[a]),piece(s,YS[b])]) for s,a,b in cands]).reshape(-1,210)
        R=self.reduce(Vs).reshape(len(cands),2,210)
        ok=[i for i in range(len(cands)) if rank(R[i])==2]
        out=[]; B=np.zeros((0,210),np.uint8)
        for i in ok:
            M=np.vstack([B,R[i]]); 
            if rank(M)==len(B)+2: B,_=rref(M); out.append(cands[i])
        return out
    def coverage(self):
        P=self.P
        r1=len(self.PB); r2=rank(np.vstack([self.PB,P.Cb]))
        return r1+P.dimC-r2
    def candidates(self, maxk=12):
        """returns dict d -> list of (s, plane) ; d=0 -> Δw=0 products"""
        m=self.m; G3=self.G.reshape(m,30,7)
        w=(np.uint64(1)<<np.arange(m,dtype=np.uint64))
        votes=defaultdict(dict)
        for y in range(1,128):
            Gy=(G3@YS[y])&1                      # m x 30
            K=nullspace(Gy)
            if len(K)==0: continue
            if len(K)>maxk: K=K[:maxk]
            S=span_all(K)                        # ns x 30
            if len(self.PB):
                NP=self.NPB.reshape(-1,30,7)@YS[y]&1      # functionals on s detecting s(x)y outside span(pieces)
                ok=((S.astype(np.int64)@NP.T.astype(np.int64))&1).any(1)
                S=S[ok]
                if len(S)==0: continue
            H=np.einsum('mol,so->sml',G3,S.astype(np.int64))&1   # ns x m x 7
            D=(H@YS[1:].T.astype(np.int64))&1    # ns x m x 127
            Dk=(D.astype(np.uint64)*w[None,:,None]).sum(1)  # ns x 127 (values y'=1..127)
            for si in range(len(S)):
                for yp in range(1,128):
                    if yp==y: continue
                    a,b=sorted((y,yp)); c=a^b
                    pl=tuple(sorted((y,yp,y^yp)))
                    key=(S[si].tobytes(),pl)
                    votes[int(Dk[si,yp-1])][key]=(S[si],pl[0],pl[1])
        return votes

def run(k,seed,maxN=110,verbose=True):
    rng=np.random.default_rng(seed); P=Problem(k,TT); st=State(P,rng)
    t0=time.time()
    while True:
        cov=st.coverage()
        if cov==P.dimC: break
        if len(st.prods)>=maxN: break
        d0,V=candidates_np(st.G,prods=st.prods)
        added=0
        for (s,a,b) in st.gain(d0):
            if st.indep(s,a,b): st.add_prod(s,a,b); added+=1
        if added:
            if verbose: print(f'N={len(st.prods)} m={st.m} cov={st.coverage()} +{added} free t={time.time()-t0:.0f}',flush=True)
            continue
        ds=list(V)[:300]
        sc={d:st.gain(V[d]) for d in ds}
        best=max(ds,key=lambda d:len(sc[d])) if ds else None
        if best is None or len(sc[best])==0:
            s=rng.integers(0,2,30).astype(np.uint8); a,b=PLANES[rng.integers(len(PLANES))]
            if st.indep(s,a,b): st.add_prod(s,a,b)
            if verbose: print(f'N={len(st.prods)} m={st.m} cov={st.coverage()} seed',flush=True)
            continue
        st.add_dir(best); n0=len(st.prods)
        for (s,a,b) in sc[best]:
            if st.indep(s,a,b): st.add_prod(s,a,b)
        if verbose: print(f'N={len(st.prods)} m={st.m} cov={st.coverage()} dir votes={len(V[best])} got {len(st.prods)-n0} nd={len(V)} t={time.time()-t0:.0f}',flush=True)
    return st
import copy
def step_children(st, D=8):
    """returns list of child states (after Δw=0 harvest, then each of top-D directions)"""
    d0,V=candidates_np(st.G,prods=st.prods)
    g0=st.gain(d0)
    if g0:
        c=copy.deepcopy(st)
        for (s,a,b) in g0:
            if c.indep(s,a,b): c.add_prod(s,a,b)
        return [c]
    ds=list(V)[:300]
    sc=sorted(((len(g),d,g) for d in ds for g in [st.gain(V[d])]),key=lambda x:-x[0])[:D]
    out=[]
    for n,d,g in sc:
        if n==0: continue
        c=copy.deepcopy(st); c.add_dir(d)
        for (s,a,b) in g:
            if c.indep(s,a,b): c.add_prod(s,a,b)
        out.append(c)
    return out
def beam(k,seed,B=8,D=8,mstop=20,mstart=26,verbose=True):
    rng=np.random.default_rng(seed); P=Problem(k,TT) if 'TT' not in globals() else Problem(k,TT)
    st=State(P,rng); t0=time.time()
    # greedy until m<=mstart
    while st.m>mstart:
        d0,V=candidates_np(st.G,prods=st.prods)
        g0=st.gain(d0)
        if g0:
            for (s,a,b) in g0:
                if st.indep(s,a,b): st.add_prod(s,a,b)
            continue
        ds=list(V)[:300]; sc={d:st.gain(V[d]) for d in ds}
        best=max(ds,key=lambda d:len(sc[d])) if ds else None
        if best is None or len(sc[best])==0:
            s=rng.integers(0,2,30).astype(np.uint8); a,b=PLANES[rng.integers(len(PLANES))]
            if st.indep(s,a,b): st.add_prod(s,a,b)
            continue
        st.add_dir(best)
        for (s,a,b) in sc[best]:
            if st.indep(s,a,b): st.add_prod(s,a,b)
    beamS=[st]
    while min(b.m for b in beamS)>mstop:
        kids=[]
        for b in beamS:
            if b.m<=mstop: kids.append(b); continue
            kids+=step_children(b,D)
        # dedupe by (m, N, cov)+G hash
        seen=set(); nb=[]
        for c in sorted(kids,key=lambda c:(-(len(c.prods)-0.5*(59-c.m)),)):
            key=(c.m, rref(c.G)[0].tobytes())
            if key in seen: continue
            seen.add(key); nb.append(c)
        beamS=nb[:B]
        if verbose: print('m',[b.m for b in beamS][:B],'N',[len(b.prods) for b in beamS],'cov',[b.coverage() for b in beamS],f't={time.time()-t0:.0f}',flush=True)
    return beamS


import base64,io,pickle,multiprocessing as mp,os
TT=np.load(io.BytesIO(base64.b64decode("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")))['T']
K=1; SEEDS=[0]; MODE='greedy'; BB,BD=8,8
def job(seed):
    import contextlib
    with open(f'/kaggle/working/log_{K}_{seed}.txt','w') as f, contextlib.redirect_stdout(f):
        if MODE=='beam':
            bs=beam(K,seed,B=BB,D=BD,mstop=20,mstart=26)
            st=max(bs,key=lambda c:len(c.prods))
        else:
            st=run(K,seed,maxN=104)
            d0,_=candidates_np(st.G,maxk=16,topd=1)
            print('ALL products in final W (dw=0, any):',len(d0),flush=True)
            # products for each hyperplane cut: best single functional among random samples
            import numpy as _np
            ims=[]
            m=st.m
        print('FINAL N',len(st.prods),'cov',st.coverage(),'m',st.m,flush=True)
    res=dict(k=K,seed=seed,N=len(st.prods),cov=st.coverage(),m=st.m,prods=[(s.tolist(),a,b) for s,a,b in st.prods])
    pickle.dump(res,open(f'/kaggle/working/res_{K}_{seed}.pkl','wb'))
    return seed,res['N'],res['cov']
if __name__=='__main__':
    with mp.Pool(min(4,len(SEEDS))) as p:
        for r in p.imap_unordered(job,SEEDS): print(r,flush=True)
