import sys
from rows import *
k=int(sys.argv[1]); r=int(sys.argv[2]); mode=sys.argv[3] if len(sys.argv)>3 else 'sub'
m=model(k); print('k',k,'tail',int(m['tail'].sum()),'nontail',int((~m['tail']).sum()))
DEAD=np.load('dead_stage.npy'); amp=np.load('parent_amp.npy').reshape(NV,15,5).transpose(1,0,2)
St=m['F'][m['tail']]; print('tail fan-outs rank',len(St))
rng=np.random.default_rng(int(sys.argv[4]) if len(sys.argv)>4 else 0)
def cellinfo(key):
    w,ri,h=key; a=h*16+(7,14)[ri]
    dead=bool(DEAD[k][a,w]) or (k>0 and False)
    return dead, float(amp[k][a,w])
def run(S,label):
    cells,nu=system(m,S)
    keys=list(cells); info={x:cellinfo(x) for x in keys}
    free=[x for x in keys if info[x][0]]
    order=sorted([x for x in keys if not info[x][0]], key=lambda x:-info[x][1])
    rej,piv=greedy(cells,nu,order)
    print(label,': dead cells free',len(free),'live cells rejected',len(rej),'amps',np.round(sorted(info[x][1] for x in rej),4).tolist()[:40], flush=True)
    return rej
if mode=='sub':
    # all r-dim subspaces spanned by subsets of his tail vectors
    from itertools import combinations
    for comb in combinations(range(len(St)),r): run(St[list(comb)],f'tails {comb}')
else:
    for t in range(3): run(rng.integers(0,2,(r,25)).astype(np.uint8),f'random S {t}')
