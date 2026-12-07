import sys, numpy as np, sim
h, ops = sim.parse(sys.argv[1]); busy=np.load(sys.argv[2])
cnt = np.array([bin(int(v)).count('1') for v in busy])
depth=0; dep=[]
for o in ops:
    if o[0]=='PUSH_CONDITION': depth+=1
    dep.append(depth)
    if o[0]=='POP_CONDITION': depth-=1
last={}
gaps=[]
for i,o in enumerate(ops):
    if o[0]=='HMR' and o[3] is None and dep[i]==0:
        q=o[1][0]; j=last.get(q,-1)
        # also bit uses
        b=o[2]; k=i-1
        while k>j:
            ok=ops[k]
            if ok[3]==b or ok[2]==b: break
            k-=1
        jj=max(j,k)
        if i-jj>1 and (cnt[jj+1:i]==cnt.max()).any(): gaps.append((i,jj,i-jj,int((cnt[jj+1:i]==cnt.max()).sum())))
    for q in o[1]: last[q]=i
print(len(gaps)); print(gaps[:40])
