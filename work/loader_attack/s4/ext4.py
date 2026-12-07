import sys,os; sys.path.insert(0,'/home/sajid/Work/google_quantum_ai/work/loader_attack')
from lib import *
import s3_ext
D15=f"{ROOT}/work/v15/stage/dfthcsos"
W=np.load(os.path.join(os.path.dirname(__file__),'table_words15.npy'))
for k in map(int,sys.argv[1:]):
    o=s3_ext.extract(k,W,D15); np.savez_compressed(os.path.join(os.path.dirname(__file__),f'dec_{k}.npz'),**o)
    isw=(o['tgt']>=11)&(o['tgt']<46)
    print(k,'products',len(isw),'word',isw.sum(),'cache-in-outputs',(o['fan'][~isw].sum(1)>0).sum(),'lin used',o['lin'].sum(1).tolist(),flush=True)
