import sim, sys, numpy as np, collections
h,ops=sim.parse(sys.argv[1])
s=sim.Sim(39,'rand',1)
fr={}
def hook(i,s):
    if ops[i][0] in sim.TOF:
        fr[i]=sim.popcount(s.mask(ops[i]))/sim.NX
s.run(ops,hook=hook)
import pickle; pickle.dump(fr,open('fracs.pkl','wb'))
c=collections.Counter(round(v*16)/16 for v in fr.values())
print(sorted(c.items()))
print('sum',sum(fr.values()))
# region summary in chunks of 1000 ops
reg=collections.defaultdict(float); regn=collections.Counter()
for i,v in fr.items(): reg[i//1000]+=v; regn[i//1000]+=1
for k in sorted(reg): print(k*1000, regn[k], round(reg[k],2))
