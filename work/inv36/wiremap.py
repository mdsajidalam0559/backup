import sys, numpy as np, sim
h, ops = sim.parse(sys.argv[1]); busy = np.load(sys.argv[2])
nq = sim.nqubits(h, ops); B=int(sys.argv[3]) if len(sys.argv)>3 else 2000
n=len(ops)
# matrix: for each block and wire: char: '.' free whole block, 'o' busy untouched, digit touches (log)
rows=[]
print('blk   '+''.join('%d'%(q%10) for q in range(nq)))
for k in range(0,n,B):
    line=''
    tch=np.zeros(nq,int)
    for op in ops[k:k+B]:
        for q in op[1]: tch[q]+=1
    bs=busy[k:k+B]
    for q in range(nq):
        bb=[(int(v)>>q)&1 for v in bs]
        if sum(bb)==0 and tch[q]==0: c='.'
        elif tch[q]==0: c='o'
        elif sum(bb)==0: c='_'
        else:
            c='123456789'[min(8,int(np.log2(tch[q])))] 
            if sum(bb)<len(bb)/2: c=c.lower() if False else c
        line+=c
    print('%5d '%k+line)
