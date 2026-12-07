import sys, numpy as np, sim, span
d=np.load('snap_c.npz'); init,wid,val=d['init'],d['wid'],d['val']; ones=(1<<(len(d['xs'])*3))-1
busy=np.load('busy_c.npy'); cnt=[bin(int(v)).count('1') for v in busy]
times=[int(t) for t in sys.argv[1:]]
for t,vecs in span.states_at(init,wid,val,times):
    B=span.Basis(); nz=0; deps=[]
    for q in range(37):
        if vecs[q]==0: continue
        nz+=1
        r,c=B.reduce(vecs[q],1<<q)
        if r: B.piv[r&-r]=(r,c)
        else: deps.append(c)
    r,c=B.reduce(ones,1<<37)
    if not r: deps.append(c)
    print(t,'busy',cnt[t],'nonzero(sample)',nz,'affine deps',len(deps),[ [q for q in range(38) if (c>>q)&1] for c in deps][:3])
