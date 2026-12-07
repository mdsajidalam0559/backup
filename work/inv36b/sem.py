"""sem.py -- semantic span analysis. Lanes = sampled x, zero outcomes.
usage: sem.py T [T...]   at each canonical op index T: rank of wire span, which named bits lie in it,
       and each wire expressed in named bits when possible."""
import sys, math, numpy as np, ls2
import os
KS=[int(a) for a in os.environ.get('KS','0').split(',')]
def sample(n=6000, seed=5):
    rng=np.random.default_rng(seed); xs=set()
    for k in KS:
        lo=max(1,1<<(20-2*k)); hi=min(3133452,(1<<(22-2*k))-1)
        xs.update(int(v) for v in rng.integers(lo,hi+1,n//len(KS)))
        xs.update([lo,hi,lo+1,hi-1])
    return np.array(sorted(v for v in xs if 1<=v<=3133452),dtype=np.int64)
def pack(b):
    return int.from_bytes(np.packbits(np.asarray(b,dtype=np.uint8),bitorder='little').tobytes(),'little')
def named(xs):
    D={}
    xl=[int(v) for v in xs]
    ks=[]; ns=[]
    for x in xl:
        k=0
        while (x<<(2*k))<(1<<20): k+=1
        ks.append(k); ns.append(x<<(2*k))
    def add(name,vals,nb):
        for j in range(nb): D['%s%d'%(name,j)]=pack([(v>>j)&1 for v in vals])
    add('x',xl,22); add('n',ns,22); add('k',ks,4)
    for t in range(1,11): D['kge%d'%t]=pack([k>=t for k in ks])
    Q=[math.isqrt(16*n) for n in ns]; R=[16*n-q*q for n,q in zip(ns,Q)]
    add('Q',Q,13); add('R',R,15)
    s=[math.isqrt(n) for n in ns]; r=[n-a*a for n,a in zip(ns,s)]
    add('s',s,11); add('r',r,12)
    y=[math.isqrt((1<<80)//n) for n in ns]   # floor(2^40/sqrt n)
    add('y',y,31)
    return D,dict(k=ks,n=ns,Q=Q,R=R,s=s,r=r,y=y)
class Span:
    def __init__(self): self.rows=[]  # (vec, combo set) reduced by leading bit
    def reduce(self,v):
        c=set()
        for piv,vec,cb in self.rows:
            if (v>>piv)&1: v^=vec; c^=cb
        return v,c
    def add(self,v,name):
        v,c=self.reduce(v)
        if v==0: return False,c
        c^={name}; piv=v.bit_length()-1
        self.rows.append((piv,v,c)); return True,c
def state_at(ops,xs,T,mode='zero'):
    s=ls2.LS(xs,mode=mode)
    for i in range(T): s.step(ops[i],i)
    return s
if __name__=='__main__':
    ops=ls2.load(); xs=sample(); D,_=named(xs); ones=(1<<len(xs))-1
    Ts=sorted(int(a) for a in sys.argv[1:]); s=ls2.LS(xs); i=0
    for T in Ts:
        while i<T: s.step(ops[i],i); i+=1
        ws=Span(); ws.add(ones,'1'); rk=0; busy=[]
        for w in range(37):
            if s.W[w]:
                busy.append(w)
                if ws.add(s.W[w],'w%d'%w)[0]: rk+=1
        ins=[nm for nm,v in D.items() if ws.reduce(v)[0]==0]
        ns=Span(); ns.add(ones,'1'); nr=0
        for nm in ins:
            if ns.add(D[nm],nm)[0]: nr+=1
        print('T=%d busy=%d rank=%d named-in-span rank=%d'%(T,len(busy),rk,nr))
        print('  in span:',' '.join(ins))
        for w in busy:
            v,c=ns.reduce(s.W[w])
            print('  w%-2d %s'%(w,'= '+'^'.join(sorted(c)) if v==0 else '?'))
