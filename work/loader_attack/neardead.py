"""Parent amplitude of every (row, column) word at the moment its Givens rotation is applied (verifier convention
from r62 dead_mask: parent <- cos parent, child <- sin parent, starting from e_0). Small amplitude = near-dead."""
import numpy as np
z=np.load('/home/sajid/Work/google_quantum_ai/work/v6/stage/dfthcsos/submission.npz')
w=z['angle_words'].astype(np.int64); edges=z['tree_edges']
A,ncol=w.shape; N=ncol+1
amp=np.zeros((A,N)); amp[:,0]=1.0
par=np.zeros((A,ncol))
for c,(p,ch) in enumerate(edges):
    th=2*np.pi*(w[:,c]%128)/128.0
    par[:,c]=np.abs(amp[:,p])
    a=amp[:,p].copy(); amp[:,ch]=np.sin(th)*a; amp[:,p]=np.cos(th)*a
np.save('parent_amp.npy',par)
P=par.reshape(A,15,5).transpose(1,0,2)
Wo=np.load('words_oz.npy'); T=np.load('table_words.npy'); D=np.load('dead_stage.npy')
for k in (9,13,14):
    ch=(Wo[k]!=T[k])&~D[k]
    live=~D[k]
    q=np.array([ (P[k][live] < x).mean() for x in P[k][ch] ])
    print(k,'changed live cells: parent amp',np.round(np.sort(P[k][ch]),4)[:12],'... quantile among live',np.round(np.sort(q),4)[:12])
for t in (1e-3,1e-2,3e-2,1e-1):
    print('live cells with parent amp <',t,'per batch',[int(((P[k]<t)&~D[k]).sum()) for k in range(15)])
