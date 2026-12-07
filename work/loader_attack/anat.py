import sys, numpy as np
from collections import Counter
from lib import *
W=words()
np.save('words_stage.npy',W)
for k in range(15):
    c=load(k); ops=parse(c)
    A,Z,Zo=states(k,W)
    v=init_bits(c.num_qubits,A,Z)
    cnt=Counter(o[0] for o in ops)
    ccx_targets=Counter()
    zdep=0; outs=0
    def tr(i,g,a,v):
        global zdep,outs
        if g=='CCX':
            if a[2]<46: outs+=1
            S=v.shape[1]//2
            # control depends on z? compare forward/reverse halves vs address function: check if value differs for same a
            for q in a[:2]:
                if np.any(v[q][:S]!=v[q][S:]): zdep+=1; break
    v=simulate(ops,v,tr)
    # check outputs
    got=np.zeros((v.shape[1],5),int)
    for j in range(5):
        for b in range(7): got[:,j]|=v[11+j*7+b].astype(int)<<b
    ok=np.array_equal(got,Zo) and not v[46:].any()
    print(k, c.num_qubits, dict(cnt), 'CCX->word', outs, 'CCX with z-dependent control', zdep, 'ok',ok)
