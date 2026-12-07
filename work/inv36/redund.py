"""redund.py -- at chosen op times (zero mode) find wires that are functions of the other busy wires."""
import sys, numpy as np, sim
h, ops = sim.parse(sys.argv[1]); nq = sim.nqubits(h, ops)
times=sorted(int(t) for t in sys.argv[2].split(','))
s_=sim.Sim(nq,'zero'); ti=0
def state(S):
    st=np.zeros(sim.NX,np.int64)
    for q in range(nq):
        st |= sim.unpack(S[q]).astype(np.int64) << q
    return st
for i,o in enumerate(ops):
    s_.step(o)
    while ti<len(times) and times[ti]==i:
        st=state(s_.S)
        u=np.unique(st); nu=len(u)
        busyq=[q for q in range(nq) if ((st>>q)&1).any()]
        det=[]
        for q in busyq:
            if not np.isin(u^(1<<q),u,assume_unique=True).any(): det.append(q)
        print('op',i,'busy',len(busyq),'distinct',nu,'determined wires',det,flush=True)
        ti+=1
    if ti>=len(times): break
