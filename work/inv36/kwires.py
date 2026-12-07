"""For checkpoints: which wires are functions of k alone (print truth table over k=0..10)."""
import sys, numpy as np, sim, math
h, ops = sim.parse(sys.argv[1]); nq = sim.nqubits(h, ops)
NX=sim.NX
x = np.arange(1, NX+1, dtype=np.int64)
k = (21 - np.floor(np.log2(x)).astype(np.int64))//2
busy=np.load(sys.argv[2]); cnt=np.array([bin(int(v)).count('1') for v in busy])
step=int(sys.argv[3])
s_=sim.Sim(nq,'zero')
res=[]
for i,o in enumerate(ops):
    s_.step(o)
    if i%step==0:
        kw=[]
        for q in range(nq):
            b=sim.unpack(s_.S[q]).astype(np.int8)
            if not b.any(): continue
            tt=[]
            ok=True
            for kv in range(11):
                m=b[k==kv]
                if m.min()!=m.max(): ok=False;break
                tt.append(int(m[0]))
            if ok: kw.append((q,''.join(map(str,tt))))
        print(i,'width',cnt[i],'kwires',len(kw),' '.join('q%d:%s'%t for t in kw),flush=True)
