import sys, math, sem, ls2
ops=ls2.load(); xs=sem.sample(); D,V=sem.named(xs); ones=(1<<len(xs))-1
ns=V['n']
def add(name,vals,nb):
    for j in range(nb): D['%s_%d'%(name,j)]=sem.pack([(v>>j)&1 for v in vals])
M=(1<<40)-1
for j in range(2,13):
    q=[math.isqrt(n<<(2*j)) for n in ns]; r=[(n<<(2*j))-a*a for n,a in zip(ns,q)]
    add('q%d'%j,q,11+j); add('r%d'%j,r,13+j)
    add('u%d'%j,[(2*a-b)&M for a,b in zip(q,r)],14+j)       # 2q - r
    add('v%d'%j,[(b-a)&M for a,b in zip(q,r)],14+j)       # r - q
    add('m%d'%j,[(-b)&M for a,b in zip(q,r)],14+j)
import re
def comp(names):
    g={}
    for nm in names:
        m=re.match(r'(.+?)_?(\d+)$',nm); g.setdefault(m.group(1),[]).append(int(m.group(2)))
    return ' '.join('%s[%s]'%(p,','.join(map(str,sorted(v)))) for p,v in g.items())
lo,hi,st=map(int,sys.argv[1:4]); s=ls2.LS(xs); i=0
for T in range(lo,hi+1,st):
    while i<T: s.step(ops[i],i); i+=1
    ws=sem.Span(); ws.add(ones,'1'); rk=0
    for w in range(37):
        if s.W[w] and ws.add(s.W[w],'w')[0]: rk+=1
    ins=[nm for nm,v in D.items() if ws.reduce(v)[0]==0 and v not in (0,ones)]
    sp=sem.Span(); sp.add(ones,'1'); nr=sum(sp.add(D[nm],nm)[0] for nm in ins)
    print('%6d rk%3d named%3d | %s'%(T,rk,nr,comp(ins)))
