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
K=5; SEEDS=[0, 1]; MODE='greedy'; BB,BD=8,8
def job(seed):
    import contextlib
    with open(f'/kaggle/working/log_{K}_{seed}.txt','w') as f, contextlib.redirect_stdout(f):
        if MODE=='beam':
            bs=beam(K,seed,B=BB,D=BD,mstop=20,mstart=26)
            st=max(bs,key=lambda c:len(c.prods))
        else:
            st=run(K,seed,maxN=104)
        print('FINAL N',len(st.prods),'cov',st.coverage(),'m',st.m,flush=True)
    res=dict(k=K,seed=seed,N=len(st.prods),cov=st.coverage(),m=st.m,prods=[(s.tolist(),a,b) for s,a,b in st.prods])
    pickle.dump(res,open(f'/kaggle/working/res_{K}_{seed}.pkl','wb'))
    return seed,res['N'],res['cov']
if __name__=='__main__':
    with mp.Pool(min(4,len(SEEDS))) as p:
        for r in p.imap_unordered(job,SEEDS): print(r,flush=True)
