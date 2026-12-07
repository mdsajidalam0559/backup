import sys,time
from rows import *
k=int(sys.argv[1]); r=int(sys.argv[2]); seed=int(sys.argv[3]); iters=int(sys.argv[4])
m=model(k)
DEAD=np.load('dead_stage.npy'); amp=np.load('parent_amp.npy').reshape(NV,15,5).transpose(1,0,2)
St=m['F'][m['tail']]
# block-76 defect of old tails
o=np.load(f's3_dec_{k}.npz'); P=o['X']&o['Y']
from s3_q import nullspace
hi=[grid(P[n])[:,0] for n in range(68)]; a=np.arange(77)
L=nullspace(np.array([np.ones(77,np.uint8)]+[((a>>i)&1).astype(np.uint8) for i in range(7)]+hi))[0]
dt=np.array([int((grid(P[n])[:,0]@L)%2) for n in m['W'][m['tail']]])
v=(dt@St)%2; print('tail defects',dt,'v weight',int(v.sum()))
rng=np.random.default_rng(seed)
def cost(S):
    cells,nu=system(m,S); keys=list(cells)
    def info(x):
        w,ri,h=x; a=h*16+(7,14)[ri]; return bool(DEAD[k][a,w]), float(amp[k][a,w])
    inf={x:info(x) for x in keys}
    order=sorted([x for x in keys if not inf[x][0]], key=lambda x:-inf[x][1])
    rej,piv=greedy(cells,nu,order)
    return len(rej), sum(inf[x][1]**2 for x in rej), rej
# start: v + r-1 of his tails
S=np.vstack([v]+[St[i] for i in range(r-1)]).astype(np.uint8)
t=time.time(); best=cost(S); print('start',best[:2],'time',round(time.time()-t,1),flush=True)
for it in range(iters):
    S2=S.copy(); i=rng.integers(1,r) if r>1 else 0
    if rng.random()<0.5: S2[i,rng.integers(0,25)]^=1
    else: S2[i]^=St[rng.integers(0,len(St))]
    c2=cost(S2)
    if (c2[0],c2[1])<=(best[0],best[1]):
        if c2[:2]!=best[:2]: print(it,c2[:2],flush=True)
        S,best=S2,c2
np.save(f'rows_S_{k}_{r}.npy',S); print('final',best[:2])
