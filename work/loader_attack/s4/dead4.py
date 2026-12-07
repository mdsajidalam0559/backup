import sys,numpy as np
sys.path.insert(0,'/home/sajid/Work/google_quantum_ai/work/chem7/tbtools')
from r62_chem_cache_dead import dead_mask
def dead15(aw,edges): return dead_mask(aw.astype(np.int64),edges,7).reshape(1219,15,5).transpose(1,0,2)
if __name__=='__main__':
    z=np.load('/home/sajid/Work/google_quantum_ai/work/v15/stage/dfthcsos/submission.npz')
    D=dead15(z['angle_words'],z['tree_edges']); np.save('s4/dead15.npy',D)
    D10=np.load('dead_stage.npy')
    print('dead per batch',D.reshape(15,-1).sum(1).tolist()); print('v10      ',D10.reshape(15,-1).sum(1).tolist())
    a=np.arange(1219); l=a%16
    print('dead words at rows 7/14 per batch',[int(D[b][(l==7)|(l==14)].sum()) for b in range(15)])
