import sim, sys, re
import numpy as np
h,ops=sim.parse('base.kmx')
pairs=[]
for line in open(sys.argv[1]):
    m=re.match(r'pair window (\d+) .* -> (\d+) ',line)
    if m: pairs.append((int(m.group(1)),int(m.group(2))))
need=set(i for p in pairs for i in p)
s=sim.Sim(39,'rand',1); rec={}
def hook(i,s):
    if i in need:
        q=ops[i][1]; rec[i]=(s.mask(ops[i]).copy(), (s.S[q[0]]&s.S[q[1]]).copy())
s.run(ops,hook=hook)
for i,j in pairs:
    mi,pi=rec[i]; mj,pj=rec[j]
    both=sim.popcount(mi&mj)/sim.NX
    eq_on_i = not ((pi^pj)&mi&sim.PADMASK).any()
    eq_on_j = not ((pi^pj)&mj&sim.PADMASK).any()
    print(i,j,sim.op_text(ops[i]),'|',sim.op_text(ops[j]),'P_i %.3f P_j %.3f both %.3f prod-equal on i-lanes %s j-lanes %s'%(sim.popcount(mi)/sim.NX,sim.popcount(mj)/sim.NX,both,eq_on_i,eq_on_j))
