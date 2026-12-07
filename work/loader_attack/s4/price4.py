import sys,os,pickle; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from chain4 import *
BW=bitcost()
for b in (8,13,14):
    vals=[]
    for ri,rho in enumerate(RHO):
        for h in range(76):
            a=h*16+rho
            for w in range(5):
                if DEAD[b][a,w]: continue
                for bit in range(5): vals.append(BW[b][a,w,bit])
    v=np.sort(np.array(vals)); c=np.cumsum(v)
    print('batch',b,'live bits rows7/14',len(v),'#<1e-4',(v<1e-4).sum(),'#<1e-3',(v<1e-3).sum(),'sum of cheapest 50/100/200/400:',[round(float(c[n-1]),4) for n in (50,100,200,400)])
# trivial solution weight for k14 tail: s_t x g_t
Ld=Loader(14); t=int(np.nonzero(Ld.m['tail'])[0][0])
w=0
for ri in range(2):
    g=Ld.contrib(t,ri,Ld.al[t,ri],Ld.be[t,ri]); w+=int(g.sum())*int(Ld.F[t].sum())
print('k14 tail rows-7/14 contribution weight (cells x outputs, before mu):',w)
for f in sys.argv[1:]:
    d=pickle.load(open(f,'rb')); rej=d['rej']
    print(f,'rejected',len(rej),'price',sum(r[1] for r in rej))
