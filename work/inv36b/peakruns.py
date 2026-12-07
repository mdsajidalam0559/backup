import numpy as np, ls2
ops=ls2.load(); wd=np.load('width_c.npy')[:len(ops)]
st=[('NORM',0,750),('ROOT',750,2750),('DIVIDER',7000,10250),('CONVERT',10250,13400),('PHASE',13400,17600),('UNDIV-A',17600,27000),('GAP+UNDIV-B',27000,33500),('UN-PRE/EXT',33500,49500),('UNNORM',53250,len(ops))]
runs=[]; i=0
while i<len(ops):
    if wd[i]==37:
        j=i
        while j<len(ops) and wd[j]==37: j+=1
        runs.append((i,j)); i=j
    else: i+=1
print('runs',len(runs),'ops',sum(b-a for a,b in runs))
tot=0
for nm,a,b in st:
    rs=[r for r in runs if a<=r[0]<b]
    opn={}
    for r in rs: opn[ops[r[0]][0]]=opn.get(ops[r[0]][0],0)+1
    tofin=sum(1 for r in rs for o in ops[r[0]:r[1]] if o[0] in('CCX','CCZ','CSWAP'))
    print('%-12s runs %3d  opened by %s  Toffoli-like inside runs %d  longest %d'%(nm,len(rs),opn,tofin,max((r[1]-r[0] for r in rs),default=0)))
