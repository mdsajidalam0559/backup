"""life.py LO HI [minlen]: busy intervals of each wire inside [LO,HI] (k=0 lanes, zero mode), with density at
mid-life, the op that opened it and the op that closed it."""
import sys, sem, ls2, sim
ops=ls2.load(); xs=sem.sample(); N=len(xs)
lo,hi=int(sys.argv[1]),int(sys.argv[2]); ml=int(sys.argv[3]) if len(sys.argv)>3 else 300
s=ls2.LS(xs); start={}; out=[]; dens={}
for i,op in enumerate(ops[:hi]):
    before=[bool(s.W[w]) for w in op[1]]
    s.step(op,i)
    for w,b in zip(op[1],before):
        a=bool(s.W[w])
        if a and not b: start[w]=(i,sim.op_text(op))
        if b and not a:
            st=start.pop(w,(0,'init')); out.append((st[0],i,w,st[1],sim.op_text(op)))
for w,st in start.items(): out.append((st[0],hi,w,st[1],'(alive)'))
for a,b,w,o1,o2 in sorted(out):
    if b>=lo and b-a>=ml: print('w%-2d %6d-%6d len %6d  open: %-22s close: %s'%(w,a,b,b-a,o1,o2))
