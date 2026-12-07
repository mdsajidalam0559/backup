import sim, numpy as np, hashlib
from fractions import Fraction
h,ops=sim.parse('base.kmx')
def fp(v): return hashlib.blake2b((v&sim.PADMASK).tobytes(),digest_size=10).hexdigest()
s=sim.Sim(37,'rand',1); lvl=0; rows=[]
for i,o in enumerate(ops):
    if o[0]=='PUSH_CONDITION': lvl+=1
    elif o[0]=='POP_CONDITION': lvl-=1
    if o[0]=='Z_POW':
        v=s.S[o[1][0]]&s.mask(o)
        a=o[4]; c='cliff' if a%Fraction(1,2)==0 else ('T' if a%Fraction(1,4)==0 else 'rot')
        rows.append((i,c,lvl,o[3],fp(v),fp(~v),sim.popcount(v)))
    s.step(o)
d={}
for r in rows: d.setdefault(r[4],[]).append(r)
for r in rows:
    if r[1]=='T':
        same=[x[0] for x in d.get(r[4],[]) if x[0]!=r[0]]
        comp=[x[0] for x in d.get(r[5],[]) if x[0]!=r[0]]
        print(r[0],'T lvl',r[2],'cond',r[3],'pop',r[6],'same-value Z_POWs',same,'complement',comp)
print('rotations:',[(r[0],r[2],r[6]) for r in rows if r[1]=='rot'])
