import pickle, re, ast, sim, numpy as np
h,ops=sim.parse('tb.kmx'); n=len(ops)
dep=pickle.load(open('lend_tb.pkl','rb'))
fr={}
# condition weight
lvl=0; L=[]
for i,o in enumerate(ops):
    L.append(lvl)
    if o[0]=='PUSH_CONDITION': lvl+=1
    elif o[0]=='POP_CONDITION': lvl-=1
# untouched runs per wire: ref[i] set
ref=[set(o[1]) for o in ops]
res=[]
for line in open('/home/sajid/Work/google_quantum_ai/work/tb_invsqrt/recomp.out'):
    m=re.match(r'(\d+) (.*) (full|cond) earlier: (\[.*\]) alive: (\[.*\])',line.strip())
    if not m: continue
    j=int(m.group(1)); ivs=ast.literal_eval(m.group(4))
    for (wp,st,end) in ivs:
        for u in range(22,39):
            if u==wp: continue
            # find latest c in [st,end-1] such that u untouched on [c, j] and dependent at some a<=c in the same run,
            # and dependent at some b>=j+1 in the same run
            # walk back from j to find run start
            k=j
            ok=True
            while k>=0 and u not in ref[k]: k-=1
            runstart=k+1   # u untouched on [runstart, j]
            if runstart>end-1: continue
            # a: some time in [runstart, end-1] with u dependent (state before op a)
            aa=[a for a in range(max(runstart,st),end) if (dep[a]>>u)&1]
            if not aa: continue
            # b: walk forward from j+1 while untouched; need dependent
            k=j+1; bb=None
            while k<n and u not in ref[k]:
                if (dep[k]>>u)&1: bb=k; break
                k+=1
            if bb is None and k<n: continue
            if bb is None: bb=n
            res.append((j,m.group(2),m.group(3),wp,st,end,u,aa[-1],bb))
            break
seen=set()
for r in res:
    if r[0] in seen: continue
    seen.add(r[0]); print(r)
print(len(seen))
pickle.dump(res,open('match_tb.pkl','wb'))
