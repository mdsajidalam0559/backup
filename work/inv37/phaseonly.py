import sim, sys
from windows import reads_writes
h,ops=sim.parse(sys.argv[1])
for i,op in enumerate(ops):
    if op[0]!='CCX': continue
    t=op[1][2]; seq=[]
    for j in range(i+1,len(ops)):
        o=ops[j]; r,w=reads_writes(o)
        if t not in r and t not in w: continue
        nm=o[0]
        if nm=='CX' and o[1][1]==t: seq.append('cx<'); continue
        if nm=='X': seq.append('x'); continue
        if nm in('Z','CZ'): seq.append(nm); continue
        if nm=='HMR': seq.append('HMR'); break
        seq.append(nm+'/'+('ctl' if t!=o[1][-1] else 'tgt')); break
    if seq and seq[-1]=='HMR':
        print(i, sim.op_text(op), seq)
