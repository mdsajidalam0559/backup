"""Single-product deletion with dead + near-dead cells free (parent amp < tau), fan-outs re-solved per output.
For each output bit o and product m: is the output still in span(other products, base) on the non-free rows?
Reports per tau the products deletable for ALL outputs, and the min number of outputs blocking each product."""
import sys
from lib import *
from gf2 import Basis
k=int(sys.argv[1]); taus=[float(x) for x in sys.argv[2:]]
W=np.load('table_words.npy'); DEAD=np.load('dead_stage.npy')
P=np.load('parent_amp.npy').reshape(NV,15,5).transpose(1,0,2)
c=load(k,'/home/sajid/Work/google_quantum_ai/work/v10/stage/dfthcsos'); ops=parse(c); A,Z,Zo=states(k,W)
v=init_bits(c.num_qubits,A,Z)[:, :NV]; prods=[]
def tr(i,g,a,v):
    if g=='CCX': prods.append(v[a[0]]&v[a[1]])
simulate(ops,v,tr)
D=W[k]^(W[k-1] if k else 0)
base=[np.ones(NV,bool)]+[((np.arange(NV)>>i)&1).astype(bool) for i in range(11)]
if k>0:
    for j in range(5): base.append(((W[k-1][:,j]>>5 ^ W[k-1][:,j]>>6)&1).astype(bool))
def tobits(t,mask):
    t=t[mask]; return int(np.packbits(t[::-1].astype(np.uint8)).tobytes().hex() or '0',16) if t.size else 0
funcs=base+prods; nb=len(base)
for tau in taus:
    free=DEAD[k]|(P[k]<tau)
    if k<14: free=free|DEAD[k]   # NOTE: for k<14 a change also moves D_{k+1}; ignored here (optimistic)
    block=np.zeros(len(prods),int)
    for j in range(5):
        mask=~free[:,j]
        vecs=[tobits(f,mask) for f in funcs]
        for b in range(6):
            tgt=tobits(((D[:,j]>>b)&1).astype(bool),mask)
            # for each m: rank test without m. Do it via one basis with m eliminated last: build basis of all except m
            # cheap trick: build full basis with combos; target combo uses m iff m essential? need min over reps ->
            # use direct test per m (130 builds) only for word products
            for m in range(len(prods)):
                if block[m]>2: continue
                B=Basis()
                for idx,vv in enumerate(vecs):
                    if idx!=nb+m: B.add(vv,0)
                if B.reduce(tgt)[0]: block[m]+=1
    ok=[m for m in range(len(prods)) if block[m]==0]
    print(f'k{k} tau={tau}: free live cells {int((free&~DEAD[k]).sum())}, deletable products {ok}, '
          f'min #blocking outputs {block.min()}', flush=True)
