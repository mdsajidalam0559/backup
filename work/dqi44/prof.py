import sys, collections; sys.path.insert(0,'/home/sajid/Work/google_quantum_ai/work/tb_dqi'); import dump
k=dump.opener(sys.argv[1]); a=int(sys.argv[2]); b=int(sys.argv[3])
cnt=collections.Counter(); conds=collections.Counter(); depth=0; maxd=0; tofd=collections.Counter(); hmr=[]
for p,nm,args,c in dump.gen(k,a,b):
    cnt[nm]+=1
    if nm=='PUSH_CONDITION': depth+=1; maxd=max(maxd,depth); conds[c]+=1; continue
    if nm=='POP_CONDITION': depth-=1; continue
    if nm in('CCX','CCZ','CSWAP'): tofd[(depth, c is not None)]+=1
    if nm=='HMR': hmr.append((p,args))
print(cnt.most_common()); print('maxdepth',maxd,'push conds',conds.most_common(10)); print('toffoli by (depth,owncond)',dict(tofd))
print('HMRs',len(hmr),hmr[:5],hmr[-5:])
