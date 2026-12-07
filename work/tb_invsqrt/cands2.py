import numpy as np, re, ast
free=np.load('free.npy'); nf=free.sum(1)
res=[]
for line in open('recomp.out'):
    m=re.match(r'(\d+) (.*) (full|cond) earlier: (\[.*\]) alive: (\[.*\])',line.strip())
    if not m: continue
    j=int(m.group(1)); ivs=ast.literal_eval(m.group(4))
    for (w,st,end) in ivs:
        mn=nf[end:j+1].min()
        res.append((mn, j-end, j, end, w, m.group(2), m.group(3)))
res.sort(key=lambda r:(-r[0], r[1]))
for r in res[:30]: print(r)
import collections
print(collections.Counter(r[0] for r in res))
