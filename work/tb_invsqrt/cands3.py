import numpy as np, re, ast, sim
h,ops=sim.parse('base.kmx')
free=np.load('free.npy')
cum=np.vstack([np.zeros((1,39),int),np.cumsum(free,axis=0)])
for line in open('recomp.out'):
    m=re.match(r'(\d+) (.*) (full|cond) earlier: (\[.*\]) alive: (\[.*\])',line.strip())
    if not m: continue
    j=int(m.group(1)); ivs=ast.literal_eval(m.group(4)); t=ops[j][1][-1]
    for (w,st,end) in ivs:
        L=j-end
        if L>0 and cum[j][t]-cum[end][t]==L: print('HIT',j,m.group(2),m.group(3),(w,st,end))
        # how long is t idle before j
    k=j-1
    while k>=0 and free[k][t]: k-=1
