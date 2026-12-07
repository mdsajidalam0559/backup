"""Sensitivity of the refit objective to single word-bit flips.
sens.py -> ../sens.npz : cost1[b,a,w,bit] = <grad_u(f + y.g), du>, du2 = |du|^2, plus per-constraint parts.
Evaluated at the public weights (x0) and v10 words; y = KKT multipliers there."""
import sys, numpy as np, torch
sys.argv=['opt.py','0']
import opt
from opt import m, x0, unpack, kkt_estimate, T1, T2, GIN
from model import IU, SQ2, N, P
from dfthcsos.scoreinfra import dfthc_math as DM
torch.set_num_threads(6)
words=m.z['angle_words'].astype(np.int64); edges=m.z['tree_edges']
def uvec(wd):
    u=DM.reconstruct_u_vectors(wd/64.0, edges); return u/np.linalg.norm(u,axis=1,keepdims=True)
u0=uvec(words)
f0,g0,y,ngf,nres=kkt_estimate(x0); print('f0',f0,'g0',g0,'y',y,flush=True)
xt=torch.tensor(x0); w,W,wabs,babs=unpack(xt)
R,B,C=m.R,m.B,m.C
def metrics(u):
    V1=u[:N]; U2=u[N:].reshape(R,B,N)
    a=torch.einsum('rc,rbc->rb',W,w)
    h=m.H0t-torch.einsum('rb,rbp,rbq->pq',a,U2,U2); h=0.5*(h+h.T)
    ev,phi=torch.linalg.eigh(h)
    lam_rows=ev[torch.as_tensor(m.pair)]
    Q=(V1.T*lam_rows)@V1
    e1sq=((Q-h)**2).sum()
    A=U2[:,:,IU[0]]*U2[:,:,IU[1]]*torch.tensor(SQ2)
    F=torch.einsum('rbp,rbc->prc',A,w).reshape(P,-1)
    Rk=F@F.T-m.M; e2sq=(Rk*Rk).sum()
    Lam=ev.abs().sum()+0.25*((wabs.sum(1)+babs)**2).sum()
    Esos=m.ecore-m.eta*m.beta-(ev.abs().sum()-ev.sum())-0.5*(W**2).sum()
    gap=m.Eu-Esos
    f=torch.sqrt(gap*(2*Lam-gap))
    g=torch.stack([e1sq/T1**2-1,e2sq/T2**2-1,(GIN-gap)])
    return f,g
ut=torch.tensor(u0,requires_grad=True)
f,g=metrics(ut); print('check f',f.item(),'g',g.detach().numpy(),flush=True)
grads=[]
for k in range(4):
    out=f if k==0 else g[k-1]
    gr,=torch.autograd.grad(out,ut,retain_graph=k<3); grads.append(gr.numpy().copy())
G=np.array(grads)   # 4 x 1219 x 76
np.save(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','grad_u15.npy'),G)
# candidates: every address, every column, bits 1..5 (bit5 also flips bit6)
cost=np.zeros((4,1219,75,5)); du2=np.zeros((1219,75,5))
for c in range(75):
    for bit in range(5):
        wd=words.copy(); wd[:,c]^=(1<<(bit+1))|((1<<6) if bit==4 else 0)
        du=uvec(wd)-u0
        du2[:,c,bit]=(du**2).sum(1)
        cost[:,:,c,bit]=np.einsum('kan,an->ka',G,du)
np.savez(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','sens15.npz'),cost=cost,du2=du2,y=y,g0=g0,f0=f0)
print('saved')
