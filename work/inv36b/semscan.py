import sys, sem, ls2
ops=ls2.load(); xs=sem.sample(); D,_=sem.named(xs); ones=(1<<len(xs))-1
lo,hi,st=map(int,sys.argv[1:4]); s=ls2.LS(xs); i=0
def comp(names):
    # compress name list: group by prefix
    g={}
    for nm in names:
        import re
        m=re.match(r'([a-zA-Z]+?)(\d+)$',nm); g.setdefault(m.group(1),[]).append(int(m.group(2)))
    return ' '.join('%s[%s]'%(p,','.join(map(str,sorted(v)))) for p,v in g.items())
for T in range(lo,hi+1,st):
    while i<T: s.step(ops[i],i); i+=1
    ws=sem.Span(); ws.add(ones,'1'); rk=0; nb=0
    for w in range(37):
        if s.W[w]:
            nb+=1
            if ws.add(s.W[w],'w')[0]: rk+=1
    ins=[nm for nm,v in D.items() if ws.reduce(v)[0]==0]
    ns=sem.Span(); ns.add(ones,'1'); nr=sum(ns.add(D[nm],nm)[0] for nm in ins)
    print('%6d busy%3d rk%3d named%3d | %s'%(T,nb,rk,nr,comp(ins)))
