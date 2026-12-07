import sys; sys.path.insert(0,'/home/sajid/Work/google_quantum_ai/work/loader_attack')
from lib import *
from collections import Counter
D15=f"{ROOT}/work/v15/stage/dfthcsos"; D10=f"{ROOT}/work/v10/stage/dfthcsos"
for k in range(15):
    c15=load(k,D15); c10=load(k,D10)
    o15=parse(c15); o10=parse(c10)
    n15=Counter(g for g,a,cn,l in o15); n10=Counter(g for g,a,cn,l in o10)
    # common prefix
    p=0
    while p<min(len(o15),len(o10)) and o15[p][3]==o10[p][3]: p+=1
    print(k,'CCX',n10['CCX'],'->',n15['CCX'],'ops',len(o10),len(o15),'common prefix ops',p, 'nq',c10.num_qubits,c15.num_qubits, dict(n15))
