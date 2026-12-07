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
K=11; SEEDS=[0, 1, 2, 3]; MODE='greedy'; BB,BD=8,8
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
