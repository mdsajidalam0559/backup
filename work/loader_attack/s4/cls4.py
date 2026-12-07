import sys,os; sys.path.insert(0,'/home/sajid/Work/google_quantum_ai/work/loader_attack')
from lib import *
from s3_dump import mat,kind,rk
from collections import Counter
for k in map(int,sys.argv[1:]):
    o=np.load(f's4/dec_{k}.npz'); isw=(o['tgt']>=11)&(o['tgt']<46)
    ks=[]
    for n in np.nonzero(~isw)[0]:
        M=mat(o['X'][n]&o['Y'][n]); kd=kind(M)
        if kd.startswith('M'):
            rows=[l for l in range(16) if (M[:,l]!=M[:,0]).any() or True]
            # rows where differs from column-constant part
            hi=M[:,0]; lo=M[0,:]
            R=M^hi[:,None]^lo[None,:]^M[0,0]
            rr=tuple(np.nonzero(R.any(0))[0].tolist())
            kd=kd+'@'+','.join(map(str,rr))
        ks.append(kd)
    c=Counter(ks)
    print(k,'cache',len(ks),sorted(c.items(),key=lambda t:-t[1])[:12])
    # where are word products: positions and pattern of word vs cache emission
    seq=''.join('w' if x else 'c' for x in isw)
    print('   seq',seq[:100],'...',seq[100:])
