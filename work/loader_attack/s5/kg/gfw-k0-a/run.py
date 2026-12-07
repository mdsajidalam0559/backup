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
K=0; SEEDS=[0, 1]; MODE='greedy'; BB,BD=8,8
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
