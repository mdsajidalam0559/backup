import sys, numpy as np
sys.path.insert(0, 'an')
import kmsim
ops, regs = kmsim.parse(open('an/base.kmx').read())
d=np.load('an/base_live.npz'); hist=d['hist']; tof=d['tof']; c=hist.sum(1)
is46 = (c==46)
cum46 = np.concatenate([[0],np.cumsum(is46)])
touch = {q:[] for q in range(46)}
for i,(kind,a,cond,ang,ln) in enumerate(ops):
    for w in a:
        if w.startswith('q'): touch[int(w[1:])].append(i)
# for each wire, gaps (between consecutive touches) where wire nonzero, covering >=1 46-times
rows=[]
for q in range(46):
    t=touch[q]
    for a,b in zip(t[:-1],t[1:]):
        if b-a>1 and hist[a+1,q]:
            n46=cum46[b+1]-cum46[a+1]
            if n46>=100: rows.append((a,b,q,n46))
rows.sort()
for a,b,q,n in rows: print(f'q{q:<2d} idle-live ops {a:6d}..{b:6d} (tof {tof[a]}..{tof[b]}) covers {n} 46-times')
