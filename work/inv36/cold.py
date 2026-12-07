import sys, numpy as np, sim, canon
h, ops = sim.parse(sys.argv[1]); busy=np.load(sys.argv[2]); nq=sim.nqubits(h,ops)
cnt = np.array([bin(int(v)).count('1') for v in busy]); W=cnt.max()
peak = (cnt==W)
bl = canon.busy_logical(ops,nq,busy)
co, idx, _ = canon.canon(ops,nq)
# touches per logical wire, in original op index
last={}; ints=[]
pk=np.concatenate([[0],np.cumsum(peak)])
for j,o in enumerate(co):
    i=idx[j]
    for q in o[1]:
        if q in last:
            a=last[q]
            if i-a>1 and ((int(bl[a])>>q)&1):
                npk=pk[i]-pk[a+1]
                if npk>0: ints.append((npk,q,a,i,ops[a],ops[i]))
        last[q]=i
ints.sort(key=lambda t:-t[0])
for t in ints[:60]: print('peakops %5d  L%-2d  %5d..%5d  %s  ->  %s'%(t[0],t[1],t[2],t[3],sim.op_text(t[4]),sim.op_text(t[5])))
print('total peak ops',peak.sum())
