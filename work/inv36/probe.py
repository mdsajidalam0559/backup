"""probe.py -- identify what each wire holds at chosen op times (zero mode, all x)."""
import sys, numpy as np, sim, canon, math
h, ops = sim.parse('base.kmx'); nq = sim.nqubits(h, ops)
NX=sim.NX
x = np.arange(1, NX+1, dtype=np.int64)
lg = np.floor(np.log2(x)).astype(np.int64)
k = (21 - lg)//2
n = x << (2*k)
s = np.array([math.isqrt(int(v)) for v in n], dtype=np.int64)
r = n - s*s
cand = {}
def addq(name, v, nb):
    for j in range(nb):
        cand[name+'[%d]'%j] = ((v>>j)&1).astype(bool)
addq('x',x,22); addq('k',k,4); addq('n',n,22); addq('s',s,12); addq('r',r,13)
for j in range(11): cand['k==%d'%j] = (k==j)
for j in range(11): cand['k>=%d'%j] = (k>=j)
keys=list(cand); M=np.stack([cand[c] for c in keys])
packs = {c: np.packbits(cand[c], bitorder='little') for c in keys}
def ident(vec):
    b = sim.unpack(vec).astype(bool)
    if not b.any(): return '0'
    if b.all(): return '1'
    # exact / complement match
    eq = (M == b).all(axis=1)
    ne = (M != b).all(axis=1)
    out=[keys[i] for i in np.nonzero(eq)[0]]+['~'+keys[i] for i in np.nonzero(ne)[0]]
    if out: return ' '.join(out[:3])
    return '? dens %.3f'%b.mean()
times = [int(t) for t in sys.argv[1:]]
s_=sim.Sim(nq,'zero'); p2l=list(range(nq)); d=0; ti=0
for i,o in enumerate(ops):
    s_.step(o)
    if o[0]=='PUSH_CONDITION': d+=1
    if o[0]=='POP_CONDITION': d-=1
    if o[0]=='SWAP' and d==0 and o[3] is None:
        a,b=o[1]; p2l[a],p2l[b]=p2l[b],p2l[a]
    while ti<len(times) and i==times[ti]:
        print('=== after op',i, 'depth',d, sim.op_text(o))
        for q in range(nq):
            print('  phys q%-2d L%-2d: %s'%(q,p2l[q],ident(s_.S[q])))
        ti+=1
    if ti>=len(times): break
