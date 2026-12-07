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
K=5; SEEDS=[0, 1, 2, 3]; MODE='greedy'; BB,BD=8,8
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
