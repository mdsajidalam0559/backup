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
K=1; SEEDS=[0, 1, 2, 3]; MODE='greedy'; BB,BD=8,8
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
