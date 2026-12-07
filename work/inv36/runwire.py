import sys, numpy as np, sim, collections
h,ops=sim.parse(sys.argv[1]); busy=np.load(sys.argv[2])
cnt=np.array([bin(int(v)).count('1') for v in busy]); W=cnt.max()
runs=[];i=0
while i<len(ops):
    if cnt[i]==W:
        j=i
        while j+1<len(ops) and cnt[j+1]==W: j+=1
        runs.append((i,j)); i=j+1
    else: i+=1
stat=collections.Counter()
for a,b in runs:
    before=int(busy[a-1]); inn=int(busy[a]); after=int(busy[b+1])
    new=[q for q in range(37) if (inn>>q)&1 and not (before>>q)&1]
    gone=[q for q in range(37) if (int(busy[b])>>q)&1 and not (after>>q)&1]
    tof=sum(o[0] in sim.TOF for o in ops[a:b+1])
    print('run %5d-%5d len %4d tof %3d  enter by %-28s new %s  exit by %-28s gone %s'%(a,b,b-a+1,tof,sim.op_text(ops[a]),new,sim.op_text(ops[b+1]),gone))
