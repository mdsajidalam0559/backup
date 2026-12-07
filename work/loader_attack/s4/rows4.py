"""Session 4: rows-7/14 linear model for v15 wired loaders, generalized classes (any number of mixed items per row)."""
import sys,os; sys.path.insert(0,'/home/sajid/Work/google_quantum_ai/work/loader_attack')
from lib import *
from s3_dump import rk
from s3_q import nullspace
HERE=os.path.dirname(os.path.abspath(__file__))
OB=[7*j+b for j in range(5) for b in range(1,6)]
def grid(t):
    g=np.zeros(1232,np.uint8); g[:NV]=t; return g.reshape(77,16)
def model(k, dec=None):
    o=np.load(dec or f'{HERE}/dec_{k}.npz'); tgt=o['tgt']; isw=(tgt>=11)&(tgt<46)
    X=o['X']; Y=o['Y']; fan=o['fan']
    K={7:[],14:[]}; mixed=[]
    for n in np.nonzero(~isw)[0]:
        G=grid(X[n]&Y[n])[:76]
        for rho in (7,14):
            col=G[:,rho]; others=np.delete(G,rho,1)
            if col.any() and not others.any(): K[rho].append(col.copy()); mixed.append(n)
    cls={}
    for rho in (7,14):
        Kr=np.array(K[rho]) if K[rho] else np.zeros((0,76),np.uint8)
        lab=[tuple(Kr[:,h].tolist()) for h in range(76)]
        u=sorted(set(lab)); cls[rho]=np.array([u.index(x) for x in lab])
    ncl={rho:int(cls[rho].max()+1) for rho in (7,14)}
    W=np.nonzero(isw)[0]
    X0=np.array([[grid(X[n])[:76,0],grid(Y[n])[:76,0]] for n in W])
    NC=max(ncl.values())
    c=np.zeros((len(W),2,2,NC),np.uint8); ok=True; yn=np.zeros((len(W),2),bool)
    for i,n in enumerate(W):
        for a,t in enumerate((X[n],Y[n])):
            G=grid(t)[:76]
            yn[i,a]=(np.delete(G[0],[7,14])!=G[0,0]).any()
            for ri,rho in enumerate((7,14)):
                d=G[:,rho]^G[:,0]
                for j in range(ncl[rho]):
                    v=d[cls[rho]==j]
                    if not (v==v[0]).all(): ok=False
                    c[i,a,ri,j]=v[0]
    tail=~yn.any(1)
    Dm=np.array([[grid((o['D'][:,j]>>b)&1) for b in range(7)] for j in range(5)]).reshape(35,77,16)
    # output-bit sanity: bit0 pure, bit6 = bit5 (+lin)
    return dict(cls=cls,ncl=ncl,K=K,X0=X0,c=c,F=fan[W][:,OB],Ffull=fan[W],tail=tail,D=Dm[OB],ok=ok,W=W,Dw=o['D'],isw=isw,o=o)
def verify(m,k=None):
    X0=m['X0']; c=m['c']; F=m['F']; cls=m['cls']; D=m['D']; bad=0; tot=0
    for ri,rho in enumerate((7,14)):
        cl=cls[rho]
        for o in range(25):
            lhs=D[o][:76,rho]^D[o][:76,0]
            for n in np.nonzero(F[:,o])[0]:
                c1=c[n,0,ri][cl]; c2=c[n,1,ri][cl]
                lhs=lhs^(c1&X0[n,1])^(c2&X0[n,0])^(c1&c2)
            for j in range(m['ncl'][rho]):
                v=lhs[cl==j]; tot+=1
                if not (v==v[0]).all(): bad+=1
    return bad,tot
def tail_space(k,m,r):
    o=m['o']; P=o['X']&o['Y']; isw=m['isw']
    cache=np.nonzero(~isw)[0]
    hi=[grid(P[n])[:,0] for n in cache if (grid(P[n])[:76]==grid(P[n])[:76,:1]).all()]
    a=np.arange(77)
    L=nullspace(np.array([np.ones(77,np.uint8)]+[((a>>i)&1).astype(np.uint8) for i in range(7)]+hi))
    St=m['F'][m['tail']]
    dt=np.array([[int((grid(P[n])[:,0]@Lr)%2) for Lr in L] for n in m['W'][m['tail']]]).reshape(len(St),len(L))
    v=(dt.T@St)%2 if len(St) else np.zeros((len(L),25),np.uint8)
    return St,dt,v,L
if __name__=='__main__':
    for k in map(int,sys.argv[1:]):
        m=model(k); bad,tot=verify(m)
        St,dt,v,L=tail_space(k,m,0)
        o=m['o']; fan=o['fan']
        b0=fan[:,[7*j for j in range(5)]].any(); b56=(fan[:,[7*j+5 for j in range(5)]]!=fan[:,[7*j+6 for j in range(5)]]).any()
        print(f'k{k}: classes row7 {m["ncl"][7]} row14 {m["ncl"][14]} sizes7 {np.bincount(m["cls"][7]).tolist()} sizes14 {np.bincount(m["cls"][14]).tolist()}; '
              f'operands const/class {m["ok"]}; word products {len(m["W"])} tail {int(m["tail"].sum())} nontail {int((~m["tail"]).sum())}; '
              f'row eq violated {bad}/{tot}; tail fan rank {rk(St) if len(St) else 0}, out rank {rk(m["F"])}; missing hi dims {len(L)} defect {dt.ravel().tolist()} v!=0 {bool(v.any())}; bit0 used {b0} bit6!=bit5 {b56}',flush=True)
