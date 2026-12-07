"""build a self-contained Kaggle script: python kg/build.py NAME K seeds... -> kg/NAME/{run.py,kernel-metadata.json}"""
import sys,os,io,base64,numpy as np
sys.path.insert(0,'/home/sajid/Work/google_quantum_ai/work/loader_attack/s5')
import s5_common
from s5_common import mixed_tensor
if os.environ.get('WORDS'):
    s5_common.W=np.load(os.environ['WORDS'])['angle_words'].reshape(1219,15,5).transpose(1,0,2)
name=sys.argv[1]; k=int(sys.argv[2]); seeds=[int(x) for x in sys.argv[3:]]
MODE=os.environ.get('MODE','greedy'); BEAM=os.environ.get('BEAM','8,8')
H=os.path.dirname(os.path.abspath(__file__))
buf=io.BytesIO(); np.savez_compressed(buf,T=mixed_tensor(k)); b64=base64.b64encode(buf.getvalue()).decode()
core=open(f'{H}/../core.py').read().replace("from s5_common import *","").replace("sys.path.insert(0,'/home/sajid/Work/google_quantum_ai/work/loader_attack/s5')","")
core=core.replace("self.T=mixed_tensor(k) if T is None else T","self.T=T")
fc=open(f'{H}/../fastcand.py').read().replace("from core import *","")
gr=open(f'{H}/../greedy.py').read().replace("from core import *","").replace("from fastcand import candidates_np","")
gr=gr.replace("P=Problem(k)","P=Problem(k,TT)")
a=gr.index("if __name__=='__main__':"); b=gr.index("import copy"); gr=gr[:a]+gr[b:]
main=f'''
import base64,io,pickle,multiprocessing as mp,os
TT=np.load(io.BytesIO(base64.b64decode("{b64}")))['T']
K={k}; SEEDS={seeds}; MODE='{MODE}'; BB,BD={BEAM}
def job(seed):
    import contextlib
    with open(f'/kaggle/working/log_{{K}}_{{seed}}.txt','w') as f, contextlib.redirect_stdout(f):
        if MODE=='beam':
            bs=beam(K,seed,B=BB,D=BD,mstop=20,mstart=26)
            st=max(bs,key=lambda c:len(c.prods))
        else:
            st=run(K,seed,maxN=104)
        print('FINAL N',len(st.prods),'cov',st.coverage(),'m',st.m,flush=True)
    res=dict(k=K,seed=seed,N=len(st.prods),cov=st.coverage(),m=st.m,prods=[(s.tolist(),a,b) for s,a,b in st.prods])
    pickle.dump(res,open(f'/kaggle/working/res_{{K}}_{{seed}}.pkl','wb'))
    return seed,res['N'],res['cov']
if __name__=='__main__':
    with mp.Pool(min(4,len(SEEDS))) as p:
        for r in p.imap_unordered(job,SEEDS): print(r,flush=True)
'''
os.makedirs(f'{H}/{name}',exist_ok=True)
open(f'{H}/{name}/run.py','w').write("import numpy as np, sys, time\n"+core+"\n"+fc+"\n"+gr+"\n"+main)
import json
json.dump({"id":f"sajid0559/{name}","title":name,"code_file":"run.py","language":"python","kernel_type":"script",
 "is_private":True,"enable_gpu":False,"enable_tpu":False,"enable_internet":False,"dataset_sources":[],
 "competition_sources":[],"kernel_sources":[],"model_sources":[]},open(f'{H}/{name}/kernel-metadata.json','w'),indent=1)
print('built',name)
