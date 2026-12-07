import numpy as np, time
N=76
tei=np.load('/home/sajid/Work/google_quantum_ai/work/chem/ref_tei_f32.npy').astype(np.float64)
st=np.load('/home/sajid/Work/google_quantum_ai/work/chem/public/state.npz')
print(list(st.keys()))
S=st['S'].astype(np.float64)
M=tei.reshape(N*N,N*N).copy()
I=np.eye(N)

M4=M.reshape(N,N,N,N)
d=np.arange(N)
M4[:,:,d,d]+=0.5*S[:,:,None]
M4[d,d,:,:]+=0.5*S[None,:,:]
M=M4.reshape(N*N,N*N)
print('sym err',np.abs(M-M.T).max())
# packed symmetric basis
iu=np.triu_indices(N)
P=len(iu[0])
# basis matrix E_k: diag -> e_pp ; offdiag -> (e_pq+e_qp)/sqrt2
idx1=iu[0]*N+iu[1]; idx2=iu[1]*N+iu[0]
sc=np.where(iu[0]==iu[1],0.5,1/np.sqrt(2))
# Ms[k,l] = <E_k, M E_l>
Mh=(M[:,idx1]+M[:,idx2])*sc  # N2 x P
Ms=(Mh[idx1,:]+Mh[idx2,:])*sc[:,None]
Ms=0.5*(Ms+Ms.T)
print('norm M',np.linalg.norm(M),'norm Ms',np.linalg.norm(Ms))
t=time.time()
ev,V=np.linalg.eigh(Ms)
print('eigh',time.time()-t)
ev=ev[::-1];V=V[:,::-1]
np.savez('/tmp/claude-1000/advisor3/Ms.npz',Ms=Ms,ev=ev,V=V,S=S)
print('neg eig sum sq',np.sqrt((ev[ev<0]**2).sum()), 'n neg',(ev<0).sum(), ev[:5], ev[-5:])
for K in [100,200,290,352,400,500,700,1000]:
    print(K, np.sqrt((ev[K:]**2).sum()))
