import sim, numpy as np
from fractions import Fraction
from anytime import reduce_basis, in_span
h,ops=sim.parse('base.kmx')
x=np.arange(1,sim.NX+1)
a=np.concatenate([(x<4).astype(np.uint8),np.zeros(sim.W*64-sim.NX,np.uint8)])
A=np.packbits(a,bitorder='little').view(np.uint64)
rng=np.random.default_rng(1)
lanes=np.unique(np.concatenate([np.arange(20000),rng.choice(sim.NX,4000,replace=False)]))
w=lanes>>6; sh=(lanes&63).astype(np.uint64)
def toint(v): return int.from_bytes(np.packbits(((v[w]>>sh)&np.uint64(1)).astype(np.uint8),bitorder='little').tobytes(),'little')
ones=(1<<len(lanes))-1
s=sim.Sim(37,'rand',1)
for i,o in enumerate(ops):
    if o[0]=='Z_POW' and o[4]%Fraction(1,4)!=0:
        v=s.S[o[1][0]]
        pat=[int((v[k>>6]>>np.uint64(k&63))&np.uint64(1)) for k in range(3)]
        B=reduce_basis([toint(s.S[q]) for q in range(37)]+[ones])
        av=in_span(B,toint(A)) is not None
        print(i,'wire',o[1][0],'u on x=1,2,3:',pat,'[x<4] affine here:',av)
    s.step(o)
    if i>17700: break
