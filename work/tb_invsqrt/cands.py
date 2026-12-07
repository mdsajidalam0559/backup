import numpy as np, re, ast, pickle
free=np.load('free.npy')
cum=np.vstack([np.zeros((1,39),int),np.cumsum(free,axis=0)])
tot=0; out=[]
for line in open('recomp.out'):
    m=re.match(r'(\d+) (.*) (full|cond) earlier: (\[.*\]) alive: (\[.*\])',line.strip())
    if not m: continue
    j=int(m.group(1)); ivs=ast.literal_eval(m.group(4))
    best=None
    for (w,st,end) in ivs:
        L=j-end+1
        ok=np.flatnonzero(cum[j+1]-cum[end]==L)
        if len(ok):
            if best is None or end>best[2]: best=(w,st,end,list(ok))
    if best:
        out.append((j,m.group(2),m.group(3),best)); print(j,m.group(2),m.group(3),best)
print(len(out))
pickle.dump(out,open('cands.pkl','wb'))
