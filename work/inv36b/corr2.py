"""corr2.py T [T..]: best single-bit match (disagreement fraction) of every busy wire against candidate bits."""
import sys, math, sem, ls2, numpy as np
ops=ls2.load(); xs=sem.sample(); D0,V=sem.named(xs); N=len(xs)
ns=V['n']; C={}
def add(name,vals,nb,lo=0):
    for j in range(lo,nb): C['%s%d'%(name,j)]=sem.pack([(v>>j)&1 for v in vals])
add('y',[math.isqrt((1<<92)//n) for n in ns],37)
q=[math.isqrt(n<<28) for n in ns]; add('q',q,25); add('rq',[(n<<28)-a*a for n,a in zip(ns,q)],27)
add('R',V['R'],14); add('n',ns,22); add('k',V['k'],4)
add('u3_',[ (64*n-math.isqrt(64*n)**2-math.isqrt(64*n))&0xfffff for n in ns],17)
i=0; s=ls2.LS(xs)
for T in sorted(int(a) for a in sys.argv[1:]):
    while i<T: s.step(ops[i],i); i+=1
    out=[]
    for w in range(37):
        if not s.W[w]: continue
        b=min(((min(d,N-d),nm) for nm,v in C.items() for d in [bin(v^s.W[w]).count('1')]))
        out.append('w%d:%s%s'%(w,b[1],'' if b[0]==0 else '~%.3f'%(b[0]/N) if b[0]/N<0.3 else '??'))
    print(T,len(out),' '.join(o for o in out))
