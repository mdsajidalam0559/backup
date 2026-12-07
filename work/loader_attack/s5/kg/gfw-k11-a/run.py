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
K=11; SEEDS=[0, 1]; MODE='greedy'; BB,BD=8,8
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
