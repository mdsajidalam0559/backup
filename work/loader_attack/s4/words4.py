import sys; sys.path.insert(0,'/home/sajid/Work/google_quantum_ai/work/loader_attack')
from lib import *
D15=f"{ROOT}/work/v15/stage/dfthcsos"
z=np.load(D15+'/submission.npz'); aw=z['angle_words']; print(aw.shape,aw.dtype, z.files)
T15=aw.reshape(NV,15,5).transpose(1,0,2).astype(np.int64)
import lib
W=words(D15)
print('loaded == table:', (W==T15).all(), (W!=T15).sum())
np.save('s4/table_words15.npy',T15)
T10=np.load('table_words.npy')
DEAD=np.load('dead_stage.npy'); print('dead', DEAD.shape, DEAD.dtype)
ch=(T15!=T10)
print('changed cells total',ch.sum())
for b in range(15):
    a=np.nonzero(ch[b].any(1))[0]; l=a%16
    print(b,'cells',ch[b].sum(),'words(addr)',len(a),'rows l:',np.bincount(l,minlength=16).tolist(), 'dead among changed', (ch[b]&DEAD[b]).sum(), 'onebody',(a<76).sum())
