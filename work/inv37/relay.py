import pickle, re, ast, sim
h,ops=sim.parse('base.kmx'); n=len(ops)
dep=pickle.load(open('lend.pkl','rb'))
def reads(o):
    if o[0]=='CX': return {o[1][0]}
    if o[0]=='X': return set()
    if o[0]=='CCX': return {o[1][0],o[1][1]}
    return set(o[1])
R=[reads(o) for o in ops]; Wr=[set(o[1]) for o in ops]
# lendable intervals per wire: within read-free runs, [first dep, last dep]
iv=[]
for u in range(0,37):
    i=0
    while i<n:
        if u in R[i]: i+=1; continue
        j=i
        while j<n and u not in R[j]: j+=1
        ds=[k for k in range(i,j) if (dep[k]>>u)&1]
        if len(ds)>=1 and ds[-1]>ds[0]: iv.append((ds[0],ds[-1],u))
        i=j+1
iv.sort()
print('lendable intervals',len(iv), 'longest', sorted(iv,key=lambda t:t[0]-t[1])[:5])
def covered(c,e,exclude):
    # greedy: can we cover [c,e] with overlapping intervals (handoff needs overlap)?
    t=c; used=[]
    while t<e:
        best=None
        for a,b,u in iv:
            if u in exclude: continue
            if a<=t<b and (best is None or b>best[1]): best=(a,b,u)
        if best is None: return None
        used.append(best); t=best[1]
        if len(used)>12: return None
    return used
hits=0
for line in open('recomp.out'):
    m=re.match(r'(\d+) (.*) (full|cond) earlier: (\[.*\]) alive: (\[.*\])',line.strip())
    if not m: continue
    j=int(m.group(1)); ivs=ast.literal_eval(m.group(4))
    for (wp,st,end) in ivs:
        if end-1<st: continue
        for c in (end-1,):
            r=covered(c,j+1,set(ops[j][1])|{wp})
            if r:
                hits+=1; print('RELAY', j, m.group(2), m.group(3), 'value in q%d [%d,%d)'%(wp,st,end), 'chain', r); break
print('hits',hits)
