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
TT=np.load(io.BytesIO(base64.b64decode("UEsDBC0AAAAIAAAAIQAuRHEy//////////8FABQAVC5ucHkBABAAXnwAAAAAAAB+FAAAAAAAAJ2Usa4tRxUFu1O+4mUPJAdYCCHxAWQgEgIiZIERAQJkAwnwFfwwtt/ZVbXnOOL6+d5zZnq6116r1vz3V7/55a9/e88/z78+/uHLr3//1ceff/j47398/vGzDx//+Nev/v7VF3/53V+/+sOX317/xRd//vrLb65//acv/vblN99/+JMff/bhZ599+Pynn//osw//+fB//Pzg3HvPNz/f/r6f/n773+vyp1uvq/68bs6K7x59rfr0/Hd/XpfvzQ6fbrwO+fTsfR3+evLTtZeqfGSZgkbmp4PmrJdUjv9uh1kyY7xEzcUcM6svGzkz31F9UKkxt6tPN/0k5nUeO6ElolzLZrOt/r/cGj/nEI/sAxd3th2ZEQtPJ61D++ZmxYgnDkQy7mU0IiKGXIyI2e1G0Rr+6J42jFlMcD2hir6HjEmUBXkExfGOR4F+QTPnM0Uzg/Hz+Hbm31hzBpqCm4q+xhPn5rEqWXkMsCaG11WPPBRaJkpdw9WZqtsX0E4jEZBv/uMePFIWKVmg+Prpu8PJpiBr4ORgFYP7bEyTUmZnjwwn3vVlitTcshycz6PtHJAkiMBITcx5Bsq5aQCZ9iEdRzDG0FoKKC6saGZ+Xbulya3S7LZaa8ZuPorvYyLxWqk2ImJxYYCJyJh5u2VMIqtVyzx682S0xZsz8T/A8fKwxjgp4vyOj8rO60LBCWm3EOQK5GyXBk1mqa8Na7qFzoduhK9V9ulyQRoaFUMHSnpmTL2S90sneHaocqDs5gKSFOpUU1uzn8y1WT+PzsHzkIgm1FdS6ZBwHroZLOyAcsOUt3PzgS4w4IJ3aT51AiTal8TotZmuAy4pCrs6E49Ty4VZ3YwPYvIS/LD1XH/7EcYK4XLl4ZZz7hI9q7smffJT1k92Z/QGcLkf5s2uoIQqgJD9wXXPztvkAZTdTXK3Bjx3bTecYZU2jB4Fr/ymRHk8J03E0FiL15ugFfIKODN+fShiT92E1R2OU3kkzmWZirPjqmyOT5sncE0Y0ekqu+z2K2M5W8flcdchnScWQoazoZon86hfaIN+8Dudo/HSmEK4l81bgje6chsfXFH0ily/zWajIn2ztWLB/ZJTkE6VNSumhFYwwrpEmudxdJhdfdhDmU6T0zI3wU/HxFBDvp3XsSmCBuRW3Mjo493WA22IslwpnQgqMTUPQByOu4v6LDoJ1J3oaeFCkFBjTCZ2uC2mDgOmWblhXg6rZDtvCko6J1d3ilRISnLDGO5s4d4XNIvcXD0nO9Tas8U/SYEJXgDZUYO9GTQPr4VqMszSKrILimGOJX1d8LZIR5MJlFIvEBFznq6XqHbkuRhyHFpQ6lY7cihnUSC3FV8DO+lqBhG6GXRt3z4/dGjm7NthLaKuX92h2wbInr40OHyiSXUQVEK9OpXh71iJ1FU5SZ6lFMVA+prgIUTNApiTSyh5Fq4jy7lHeePyY8/O6WC5MJskl5OHU6kRpGO3D6/UsZHM2K9LTucbhZg8J+r37fwcb4t7AWVPAII6vsZtMPLB4xbKZ57jZmVrQJgKObc8LwilXy5m+cR7Ve+elHMGoJscV8eFmc1Fc2Y6iBjh7OIDOC80FznbKtrCTDLLg/MwwCeO+X4ignlYmyo9+Wbzsns1wrfDsuNEEZEK0rwT7h7UVl6HXnz53UzDQitWqJhVWQvlZH5jwaiKFy4bhYa4DjDO4/G2+c24vCKu07JZm2YHpofw1DOF0aFnNwKWp8SaiN9iHAz3O6QPNjuT8NSHMmyAErbA8vixwQv9M9mZo4x5CQHuNkuzGznoWY64+A57/C2waapvsXkVRO/hWHIlbaVU0+wlmFQ0bD7aaPIP/Da9tVjMkYoUjDTH8SJvENZ7uDubcJvBVMRTatf3x9VRDgObwVgMPC9lvlyA2Y31wZGDi4Byp3VxL3n3uJOtUdXhE2wyH6vcaxWQodYNBW+17rE1Wdd5Kwj79UuApbWr8lwpm8l702hcaebJXUDNlBw+O9A52cig7qbNAeLtz2IwNQXr6yH1f4YnXgeyeRPUzZId66mQ67RDWpM3Lpg5KUw9ynxrn/RddsB5xeRv5zjhN6zQ1qn/NKJdNc/Vu4TBBJyQYMdVB9iFPA9RJ79O9NMaRJAjluCAu61CqVYDnog4S8MPAlYkVEdGFjaubY2LVg+PJ3vtCkz8zCqFOtimcuzMmZ2sbbwxUMm0KWBTJHEFVenZntl3gjqqhmZrqDrqk85Mvm/NybOcN6DXkD6dXJjEHI+A63QBXzu0n9F9GDcdjY13bUBtHkCYlBlZcs4bFUY6yOogKVWkU9Od1m8ezmmQGIDbIr8sjgLvhG8/YGTDMmpkICLnFubKw40xY6pFmeLvPUPqzn4wL0FGR+hyl6g2sb4vFv2jZ+df/0PYaJINV9sLuzCxhY6N0STQnOMqAw2nD1oeefQ1AKNhestFPkzTxcMw7hZCUqPFTiDM1uwi32uW/faAlAyVbrVRvmD6fkD1vX3uqrx/GxPHElvx1I3gfTLSxhSTuBGQMuCTF56cb+owUSRJJsHdTCzzMhjeu1ZUOOCheAal1ZP0rXM4Uc6exQfolkCL8invj5q5e0hfN1iEXjDZ3muuEXiqYCVTKwAaHuZ8TSWIdE22LodqbgWtHTzcF0RyT5LVuu1pjnBRffHqRCzcoMODCtaJYOEfJv2LdY9jb40kPdAa8Se86vuDjv7tzDG8BnsGFN6MpnJmHkPx0A0NJlDaHXiPqa88b87a8R0v6HeKo3QgsjT49ARwWdDrpxjwSjh4QxapjWar71Yv/N5t2f7vbKW+QjRm4TUPKGdjmPRDFJ6k4mkkEzOg7E1WI+i4d2sl8qqp9rGh2wZGEdl5ZKKFtyqaUH1HAN8z3m7kloP2grheKfpjYW6GX0BTLXOTKGOS3FrsKwITI6ig3duTU6Qhza5qSItWI1c/OhSzW5RYXU/VvAmapDShG3jQcdAp1pCa0or6dMH9uRP3hJChs+/6q+957EROQDj+Rsc9Vbbwi7oedByiX9IJJdyM2xUP1jZX3sqBm0oZKmvvLwO7f3LLtNKZd9xEcPeMU9tmSmYTagzNvFvWms68lhcoJTXC2WGmFsvuKOogS4YuqlPXOqDox9rMtkjQoW3d2AaO7+ecLsnBg6oMdQdLU6dA+roslHExLioTZsUmlUj4N192C0+WvyY2DzccE87tfHPlKJYVKXwY9leBMi+9DNUiszsJl+bMjEONSmPTwguKBzfcfhV/gmXKk1207fSGp6oT51LDxatg2aHJK/zRoTnaiObsCSNN7PDddIY8OlaD83QSiqTLZg1AWiJyWSAdScF3wfWo2BXqj+INxkdvDTAAxhtcim1RSY18rIMvb3q17wMPz1nBSR0ctcK9HGp+raPPnLUt07TSO/LrnM7ibir8vjRz2R0MYQZdh8PeABgiZ5gyZmqZYxBITzir5aNW1TO5yL9ztVzuIQUbiaMowrnGDp2kGfLQFqTjvV6ugBWyKrhsEnk9tmePWjuKMfTdgIBlSWB0em7Jc5Tch5Vwt2EZWjAY2oU294aHdvExQBohCufiF6+A9It0bQkO7ADyPokfVQWiaQCzC8DxwbI4hNaE8SmGDTGG3Y8VY8MYYMyYUINbfttjenkzqbEelN3qm47OaLbUcw0EDsBh0ihy1heu0+hYLMlnD4qXTlP5DCtjs9PNVhP9KpQ6qceM5ushFTNEz941ndWz3rdE7qFrSjZOwyjzicJdqtyOtHYa87xz7DUM4PmJuW8BjEwNBxDrNGXcMAjWTIL1Z/xq8Lpp3zUsvgTXs/Z+9vL2Oiaeo/q8TAKf/+JBZ9ttCNxNn4/8lQhAVghcJ8AwKFjO1+BOt6xFqcMG4DjFcsTADkf5Z/kHKVo0dvjcVdthYM+Qw9RjE3H7ebA/vWEA73Ec1o/Eegn/s3FPHrFGP/RzeSYQRqedily+Oe2I9l70r8JX+km8mYFJ4/eQgKRGfpawdjzHKWeWF4q+P7KlsAIerYv1DIGPGILxMy+o395E9hxgSzzAvvgMvU8S2nvdVmPI09D9Q9fvOn2+x5z3Pa/m+KI42VKIIy7Nad0hgmCUqBo5TUMJKH1yZj9CTyl8MBu1ZcdEjMRjCXisc4+rsJn9NZOeBUrmPE+Fs/11ktDoisDlSBGGvy7H3nQ61mL2kjs4OpSY8sUS+xK4e8ebO4lmNZYlXI0eVxtwaFkNXIS3cxE1pbqVYElxpm+HJj7CMFtM3LJNXCqyKlBsWTdqLnqiJZ7Px5lBrBZYOOJQemawI7bogNRFCcpjtHllFHxd5YWhkzPj7HoGCh1AfWvk8DgiHr8t1fPIWZBis3y37YEbyyIPmUhaDmmBAYdb3w+mfR8+9NTRUK/YsP3xekq2Hl3VdooNBTiPhIPa3Fl9F2qgBdm7JqsnUpPodm3GoqVz8imHwuosOAGK0XtU3Lt+KTupLr+oZmchtqOCVqoPPkqTNI/jY45QIpC1x8L1ShNdXHWou+dbbdHVWp7ow2aFBSGibuFC3Mn2MCackoLdbh7U3XGOVNjJGCRHXVrfNGbhmpQnmQWYojEdtNY0Z6xTnAw++DlLEuTyyiEBRzxRueP2oiIzxgo7BR1CAqmX6oKs23U/amI6O1fAcbWKBzUp481Qh0GP42j7wYIOL3hpZDtn8bQ+63Q+fnQ03J4ds+1szG18lNXZ7mSINgHBceXEnfMc6HQExJpjuG3dKI7BQki6aGQJyhs4LSttjsXO/4Unxy32hrjJgnhrHdvk2E5L+0WNGYHW4gf8RZ849s5BNIpIwDIh4eSEnaegecZBPeU7a2oL2iOpZIp0/Wx3dg6PXuSrlK+Otg6ABXvHw4Q5I5XbdetohF4GNk+XkoDvgO8ixz6Sr715C+wAVnhr21zrWC3NbBb3i+v3V8lxaJagIHouAejmHWPT41lrOOJmZYPkrMo+tSPw93wvH+d6Y0K/1WKNKt/nSSaNcZOTCdCRLOPNQ1RHy0XoajtSm2O/rmc8ajn2gsnZ+57r3eC2SfPUUN0ixyhO1LU5O46eNHnbLHDuJnle7VLMO0c5yex0LtS4DzAY2e1g8nui02iseDo27aJ+T+faLgEZPwacZ+I9M+w0S6mi0O0Cu2asxwwhFFoWcytZE1uPLR8SlHGhumvvY8rYUxm0FAZulEjHaGQyi7ryQVjQbeJsExZVaGtsbrXl0s6trwRTC02jzIrWCxmHpYI2HrE4rhDScNbqWImR3valXGY1qgkeMkjKKizHCHlBXMrKbWLmyk4sMfRUqFjyZoSqdryilBCD/KsTBm/ADQNteyZowqZimEsFdlVhQn/i9E756p9vAEkcL2f+shgMMjRO0y2MtqkxRc2Pgwt9vvc5BqXGvho8ndIwYOcgswX/LFnTyy4r5+P0laB8aL82U/Q0y575XxKLN2neWR/XUzNrzixus02wIkvoMf8V1Ny5Gdo95lNDZl/dz0bxDZezrcKyVY2KjZ6xwk3jgfysZaVaI1Ua8i+yadr93lkeXuMBj6i6HAZah1zHzxl3hFmL/mkH3IWnDncItLdShApo68QtRVyYXmXkyLHDBRmg7mG1VrrUY68D7zdNuLf6ptlRF7WecBwDpEeF8PvsUVhCiFRNBczOs1qDb3fNa4ouSAaQ/0ZCk7BwtAssV99SsWB58rSPj8N3fa9QQ7jdc7dhnreE5l7+1vk1dmXGFrx4/cg+1BCZKKvloj9D0apl5HLXFPGJRBfKT3ZuVoBmvXVHfRvr1pW3oK9zr5g5iGz06XTVSFtNylr8ienHT0FWw3zebKBmJpi07no8kTOWfAQhWhDvGCWJQjhnhSO7dpwtZGW2OQ2H8uD8niuXp+3SHAwOGOp8Uv6+yVuyI21m0CDGaNEkXZsuv7VtXPGBW13jyp6ohA9Ga3yRyhAyuNJ1vOw4O3WtOwpfenafqt2w3dKYUmTMKZ4yPD++Qie0Pw4iSIKRel4KFMDKzODmvqLuwW1gOojyeWytvDpw3PQI/9aU68TC01D5gD8NX6MvtV4fi0MQo/JnGOSI0UCO1x8EJpRydrei/mXW6aVSaRhcJJbTLajV+Nj94Ke90/vSjPL2rB1YtwdpJZz8goqARK3etSxEAdvUbjyIi6ulupLehGw3E/852I32XK8Z0k/qFCwT0gxtlhyKv+DzNJs8ih68x+A3asOZmfR43w/vTRgLvZkzU0p4m+5kxnJxtk+LXbuEGDyb90qfezX05qaITNb8XgraRi+c4/8mo6R4YzvdVyoSATr5t5fldqMDLNLHQxe3CnTFprVjnBb7MODREeENiFbL1LOtgwXb1Qd4K14TfLVpCVukdyupdhzBV3es0+WBG33Xi+NxthVErnJS0uXfk/AMXBbd3oLGGfqYJmD+JHyyKAh5zOVHA/nXmOAl9dEE0shxaWXO25qddZJd7KajsULOkgi4375I4nYfY/ujYZqrzJzvbimHYwvvjYCV3dM26uVWGWj5mD7AofXFGk7WPfHRRL5od0CMMnM8E2aZanQqkfEV0eywT5s7RWtwm0lbSzAwD46Y8wN7MyB5TqrE4/G3TzD33Ycj2sFaymi0CrwGklcvj+/hf3FpznuXuz9JX7rKXPI1mV3fHAQgiZZzWcOqpHjKctFvaaEqYFOgS33TneCtWwS/MiWjOU5HjlusXt/ThdZIpLknzjthudabWE+8+Usi/i8imMnY7WNmJJfDj8Vp7rPx7RBpVo4Vb9XjZfp7cg5Srnrcsu1rc8b8w/jmZDsIhFF6Gj1wAwbvCZl6+Y29kwaPJMG8DlASlM8etPkuTBjsvO2gpa47GU6Gr6c5VaoHte3huAzTUjT5OhinEePs21fKzMtIHeJJ53UADk+p3jOpJ/pR1653YkzvrsQEx6KmWuvx1XHmcVQ61PAw5OYWdts3SzURYsi2wucnttg8sLqFKT3WRwN0YdCE3RKPGArJs5bqVm14vI4tOpPkzfKOYtDXu89I5CAt1J4RPluARuxdtSb/dLaUjODvbv4PUEsBAi0DLQAAAAgAAAAhAC5EcTJ+FAAAXnwAAAUAAAAAAAAAAAAAAIABAAAAAFQubnB5UEsFBgAAAAABAAEAMwAAALUUAAAAAA==")))['T']
K=7; SEEDS=[0, 1, 2, 3]; MODE='greedy'; BB,BD=8,8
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
