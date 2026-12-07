import sim, numpy as np
h,ops=sim.parse('b1.kmx')
s=sim.Sim(39,'rand',1); res=[]
def hook(i,s):
    op=ops[i]
    if op[0] in sim.TOF:
        m=s.mask(op); S=s.S; q=op[1]
        if op[0]=='CCX': p=S[q[0]]&S[q[1]]
        elif op[0]=='CSWAP': p=S[q[0]]&(S[q[1]]^S[q[2]])
        else: p=S[q[0]]&S[q[1]]&S[q[2]]
        f=p&m&sim.PADMASK; nf=sim.popcount(f)
        if nf<20000:
            idx=np.flatnonzero(sim.unpack(f)); res.append((i,sim.op_text(op),nf,int(idx.max())+1 if nf else 0))
s.run(ops,hook=hook)
for r in res: print(r)
