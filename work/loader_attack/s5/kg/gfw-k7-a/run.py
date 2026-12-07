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
K=7; SEEDS=[0, 1]; MODE='greedy'; BB,BD=8,8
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
