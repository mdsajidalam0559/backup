import sys, numpy as np, sim
h, ops = sim.parse(sys.argv[1]); busy = np.load(sys.argv[2])
nq = sim.nqubits(h, ops)
cnt = np.array([bin(int(v)).count('1') for v in busy])
tof = np.cumsum([1 if o[0] in sim.TOF else 0 for o in ops])
W = cnt.max()
runs=[]; i=0
while i < len(ops):
    if cnt[i]==W:
        j=i
        while j+1<len(ops) and cnt[j+1]==W: j+=1
        runs.append((i,j)); i=j+1
    else: i+=1
print('runs at width',W,len(runs))
# coarse profile
for k in range(0,len(ops),1000):
    seg=cnt[k:k+1000]; print('ops %5d-%5d tof %4d max %d n37 %4d min %d'%(k,k+999,tof[min(k+999,len(ops)-1)],seg.max(),(seg==W).sum(),seg.min()))
# free wires (idle) in each run: wires zero across run
full=(1<<nq)-1
for (a,b) in runs:
    andm=full
    for t in range(a,b+1): andm &= int(busy[t])
    free=[q for q in range(nq) if not (int(busy[a])>>q)&1]
    print('run %5d-%5d len %4d tof %4d-%4d free %s'%(a,b,b-a+1,tof[a],tof[b],free))
