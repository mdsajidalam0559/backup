"""second-order single-flip costs q1 (g1 units), q2 (g2 units) for all (address>=76, column, bit). -> sens2.npz"""
import sys, os, numpy as np, torch
sys.argv=['opt.py','0']
import opt
from opt import m, x0, unpack, T1, T2
from model import IU, SQ2, N, P
from dfthcsos.scoreinfra import dfthc_math as DM
words=m.z['angle_words'].astype(np.int64); edges=m.z['tree_edges']
def uvec(wd):
    u=DM.reconstruct_u_vectors(wd/64.0, edges); return u/np.linalg.norm(u,axis=1,keepdims=True)
u0=uvec(words)
w,W,_,_=unpack(torch.tensor(x0)); w=w.numpy(); W=W.numpy(); R,B,C=m.R,m.B,m.C
a_rb=np.einsum('rc,rbc->rb',W,w).reshape(-1)          # per two-body vector
A=m.A.numpy()                                          # R,B,P
F=np.einsum('rbp,rbc->prc',A,w)                        # P,R,C
v=np.einsum('prc,rbc->rbp',F,w).reshape(R*B,P)         # v_rb
vn2=(v**2).sum(1); wn2=(w**2).sum(2).reshape(-1)
q1=np.zeros((1219,75,5)); q2=np.zeros((1219,75,5))
for c in range(75):
    for bit in range(5):
        wd=words.copy(); wd[:,c]^=(1<<(bit+1))|((1<<6) if bit==4 else 0)
        u1=uvec(wd)[N:]; uo=u0[N:]
        dot=(u1*uo).sum(1)
        q1[N:,c,bit]=a_rb**2*2*(1-dot**2)/T1**2
        dA=(u1[:,IU[0]]*u1[:,IU[1]]-uo[:,IU[0]]*uo[:,IU[1]])*SQ2
        dA2=(dA**2).sum(1); dAv=(dA*v).sum(1)
        q2[N:,c,bit]=(2*dA2*vn2+2*dAv**2+4*wn2*dAv*dA2*0+wn2**2*dA2**2)/T2**2
    print(c,flush=True) if c%25==0 else None
np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','sens2_15.npz'),q1=q1,q2=q2,a_rb=a_rb)
