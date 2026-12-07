import sys; sys.path.insert(0,'/home/sajid/Work/google_quantum_ai/work/tb_dqi')
import kmb, numpy as np
k=kmb.read('/home/sajid/Work/google_quantum_ai/work/v6/stage/dqi.kmb')
print('nq',k.num_qubits,'nb',k.num_bits,'ops',len(k.ops),'tags',len(k.tags), k.tags[:20])
o=k.ops; base=o&0x7F
tof=(o&0x7C)==0x30
hmr=base==0x50
push=o==0x81
cond=(o&0x80)!=0
B=1_000_000
for s in range(0,len(o),B):
    sl=slice(s,s+B)
    print(s//B, 'tof',int(tof[sl].sum()),'uncondtof',int((tof[sl]&~cond[sl]).sum()),'hmr',int(hmr[sl].sum()),'push',int(push[sl].sum()),'condops',int(cond[sl].sum()))
