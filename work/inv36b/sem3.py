import sys, math, sem, ls2
ops=ls2.load(); xs=sem.sample(); D0,V=sem.named(xs); ones=(1<<len(xs))-1
ns=V['n']; D={}
def add(name,vals,nb):
    for j in range(nb): D[(name,j)]=sem.pack([(v>>j)&1 for v in vals])
J=14
q=[math.isqrt(n<<(2*J)) for n in ns]      # 25 bits, bit 24 = 1 ; Q = q>>12
add('q',q,25); add('q+1',[a+1 for a in q],25); add('q-1',[a-1 for a in q],25)
y=[math.isqrt((1<<92)//n) for n in ns]    # floor(2^46/sqrt n) : 36..37 bits
add('y',y,37)
lo,hi,st=map(int,sys.argv[1:4]); s=ls2.LS(xs); i=0
for T in range(lo,hi+1,st):
    while i<T: s.step(ops[i],i); i+=1
    ws=sem.Span(); ws.add(ones,'1')
    for w in range(37):
        if s.W[w]: ws.add(s.W[w],'w')
    g={}
    for (nm,j),v in D.items():
        if v not in(0,ones) and ws.reduce(v)[0]==0: g.setdefault(nm,[]).append(j)
    print(T,' '.join('%s%s'%(k,str(sorted(v)).replace(' ','')) for k,v in g.items()))
