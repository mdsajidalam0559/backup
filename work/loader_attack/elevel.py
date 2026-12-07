"""Session 3: last-level ("E") instance of a wired loader.
  T_E[i,l,h] = sum_{n in A} beta_n[i] P_n[l,h] + sum_{n in E} s_n[i] (y1_n[l] a2_n[h] + y2_n[l] a1_n[h])
i over a basis of E (span of fan-outs of the last products), l over 13 normal-row mixed coords, h over 75 high
mixed coords.  A = earlier products (P_n fixed, beta free), E = last-level products (all free).
  elevel.py K            -> verify maoxin's solution, print sizes
  elevel.py K N out.cnf [dead]  -> write CryptoMiniSat CNF+XOR ("x" lines) for N last-level products;
                            'dead' adds free bits for batch-K dead words whose 5 output bits lie in E (K=14 only)."""
import sys
from lib import *
from s3_dump import rk
from s3_q import nullspace,rowbasis
from s3_tab import tensor,NRW
OB=[7*j+b for j in range(5) for b in range(1,6)]
def instance(k):
    W=np.load('table_words.npy'); d=np.load(f's3_parts_{k}.npz'); F=d['F'][:,OB]; Y=d['Y'][:,NRW][:,1:]; A=d['A'][:,1:]  # A rel. h=0, 75 cols
    N=len(F); nt=int(Y.reshape(N,2,13).any(2).any(1).sum())
    Eb=rowbasis(F[nt-38:nt].copy()); e=len(Eb)
    inE=np.array([rk(np.vstack([Eb,F[n:n+1]]))==e for n in range(nt)])
    # dual functionals: phi_i(e_j)=delta_ij, zero on a complement (pivot-free coordinates)
    piv=[int(np.nonzero(r)[0][0]) for r in Eb]
    Phi=np.zeros((e,25),np.uint8)
    for i,p in enumerate(piv): Phi[i,p]=1          # Eb is reduced echelon -> coordinate functionals at pivots
    assert ((Phi@Eb.T)%2==np.eye(e,dtype=np.uint8)).all()
    T=tensor(k,W)[:,NRW,:][:,1:,1:]                 # 25 x 13 x 75 (rel. l=0, h=0)
    TE=np.tensordot(Phi,T,axes=(1,0))%2
    Y3=Y.reshape(N,2,13); A3=A.reshape(N,2,75)
    P=(np.einsum('nl,nh->nlh',Y3[:,0],A3[:,1])^np.einsum('nl,nh->nlh',Y3[:,1],A3[:,0]))   # N x 13 x 75
    S=(F@Phi.T)%2                                   # E-coordinates of every fan-out
    return dict(TE=TE.astype(np.uint8),P=P,S=S.astype(np.uint8),Y=Y3,A=A3,inE=inE,nt=nt,Eb=Eb,Phi=Phi,piv=piv)
if __name__=='__main__':
    k=int(sys.argv[1]); I=instance(k); nt=I['nt']; inE=I['inE']; e=len(I['Eb'])
    idxA=[n for n in range(nt) if not inE[n]]; idxE=[n for n in range(nt) if inE[n]]
    tail=list(range(nt,len(I['S'])))
    res=I['TE'].copy()
    for n in idxA+idxE: res^=np.einsum('i,lh->ilh',I['S'][n],I['P'][n])
    print(f'k{k}: dim E {e}, earlier products {len(idxA)}, last-level products {len(idxE)}, tail {len(tail)}; residual of his solution: {int(res.sum())} nonzero of {res.size}')
    print('  tail fan-outs in E coords nonzero:',int(I['S'][tail].any(1).sum()),'(tail has P=0)')
    if len(sys.argv)>3:
        Np=int(sys.argv[2]); out=sys.argv[3]; dead=len(sys.argv)>4
        nv=[0]
        def new(n=1):
            v=list(range(nv[0]+1,nv[0]+n+1)); nv[0]+=n; return v
        beta={n:new(e) for n in idxA}
        s=[new(e) for _ in range(Np)]; y=[[new(13),new(13)] for _ in range(Np)]; a=[[new(75),new(75)] for _ in range(Np)]
        cl=[]; xs=[]
        def AND(u,v):
            t=new()[0]; cl.extend([(-t,u),(-t,v),(t,-u,-v)]); return t
        sy=[[[[AND(s[n][i],y[n][j][l]) for l in range(13)] for i in range(e)] for j in range(2)] for n in range(Np)]
        free={}
        if dead:
            DEAD=np.load('dead_stage.npy')[k]
            from collections import defaultdict
            fr=defaultdict(list)
            for w in range(5):
                Wd=np.zeros((5,25),np.uint8); Wd[np.arange(5),5*w+np.arange(5)]=1
                # basis of E ∩ span(word bits): combos c with c@Wd in rowspace(Eb)
                K=nullspace(np.vstack([Wd,I['Eb']]).T.copy())          # relations among rows
                vecs=rowbasis((K[:,:5]@Wd)%2) if len(K) else np.zeros((0,25),np.uint8)
                for adr in np.nonzero(DEAD[:,w])[0]:
                    l=adr%16; h=adr//16
                    if l in (0,7,14) or h==0 or h>=76: continue
                    for dvec in vecs:
                        v=new()[0]; co=(I['Phi']@dvec)%2
                        for i in np.nonzero(co)[0]: fr[(int(i),NRW.index(l)-1,h-1)].append(v)
                        free[v]=(w,int(adr),dvec)
            print('  free dead bits',len(free))
        for i in range(e):
            for l in range(13):
                for h in range(75):
                    lits=[beta[n][i] for n in idxA if I['P'][n][l,h]]
                    for n in range(Np):
                        lits.append(AND(sy[n][0][i][l],a[n][1][h])); lits.append(AND(sy[n][1][i][l],a[n][0][h]))
                    if dead: lits.extend(fr.get((i,l,h),[]))
                    xs.append((lits,int(I['TE'][i,l,h])))
        with open(out,'w') as f:
            f.write(f'p cnf {nv[0]} {len(cl)+len(xs)}\n')
            for c in cl: f.write(' '.join(map(str,c))+' 0\n')
            for lits,rhs in xs:
                if not rhs: lits=[-lits[0]]+lits[1:]
                f.write('x'+' '.join(map(str,lits))+' 0\n')
        print('  wrote',out,'vars',nv[0],'clauses',len(cl),'xors',len(xs))
