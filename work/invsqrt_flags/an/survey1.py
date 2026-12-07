import sys, numpy as np, pickle
sys.path.insert(0, 'an')
import kmsim
ops, regs = kmsim.parse(open('an/base.kmx').read())
d=np.load('an/base_live.npz'); hist=d['hist']; tof=d['tof']; c=hist.sum(1)
is46=(c==46); cum46=np.concatenate([[0],np.cumsum(is46)])
touch={q:[] for q in range(46)}
for i,(kind,a,cond,ang,ln) in enumerate(ops):
    for w in a:
        if w.startswith('q'): touch[int(w[1:])].append(i)
# intervals: wire q untouched between ops a and b (exclusive); state valid at times a+1..b ; 46-times counted in hist index a+1..b
ivs=[]
for q in range(46):
    t=touch[q]+[len(ops)]
    for a,b in zip(t[:-1],t[1:]):
        if b-a>1 and hist[a+1,q]:
            n46=int(cum46[b+1]-cum46[a+1])
            if n46>=1: ivs.append((a,b,q,n46))
print('intervals covering >=1 46-time:',len(ivs))
start={}
for iv in ivs: start.setdefault(iv[0],[]).append(iv)
sim=kmsim.Sim(ops,regs['x'])
NW=16384//64  # x-1 <16383 -> first 256 words cover x in 1..16384
res=[]
for i in range(len(ops)):
    sim.step(i)
    for iv in start.get(i,[]):
        v=sim.get(f'q{iv[2]}')[:NW].copy()
        res.append((iv,v))
pickle.dump(res,open('an/survey1.pkl','wb'))
def bits(v,n): return np.unpackbits(v.view(np.uint8),bitorder='little')[:n]
out=[]
for iv,v in res:
    b=bits(v,16383)   # index i -> x=i+1
    c64 = b[:63].min()==b[:63].max()
    c4096 = b[:4095].min()==b[:4095].max()
    c16384 = b.min()==b.max()
    out.append((iv,c64,c4096,c16384,int(b[0])))
print('const on x<64:',sum(o[1] for o in out),' x<4096:',sum(o[2] for o in out),' x<16384:',sum(o[3] for o in out))
pickle.dump(out,open('an/survey1_out.pkl','wb'))
for iv,c64,c4096,c16384,val in out:
    if c4096: print('C4096' if not c16384 else 'C16384',iv,val)
