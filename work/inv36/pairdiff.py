import sys, numpy as np, sim
h,ops=sim.parse('base_c.kmx'); nq=37
pairs=[(1,65536),(3,196608),(5,327680),(47,47*65536),(7,7*65536)]
times=set(range(0,len(ops),2000))
s=sim.Sim(nq,'zero')
def bit(v,x): return int((v[(x-1)>>6]>>np.uint64((x-1)&63))&np.uint64(1))
for i,o in enumerate(ops):
    s.step(o)
    if i in times:
        out=[]
        for a,b in pairs:
            d=[q for q in range(nq) if bit(s.S[q],a)!=bit(s.S[q],b)]
            out.append(d)
        print(i,out)
