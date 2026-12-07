"""Session 3: joint rows-7/14 re-solve for a run of wired loaders with fewer tail products, don't-care cells.
usage: chain.py OUT k:r [k:r ...]      (consecutive wired loaders; last one's batch is only changeable if k==14)
Saves OUT.npz: per loader c bits, tail g, S; new words for the batches."""
import sys,time,pickle
from rows import *
from s3_q import nullspace
DEAD=np.load('dead_stage.npy'); AMP=np.load('parent_amp.npy').reshape(NV,15,5).transpose(1,0,2); T=np.load('table_words.npy')
def tail_space(k,m,r):
    o=np.load(f's3_dec_{k}.npz'); P=o['X']&o['Y']
    hi=[grid(P[n])[:,0] for n in range(68)]; a=np.arange(77)
    L=nullspace(np.array([np.ones(77,np.uint8)]+[((a>>i)&1).astype(np.uint8) for i in range(7)]+hi))[0]
    St=m['F'][m['tail']]
    dt=np.array([int((grid(P[n])[:,0]@L)%2) for n in m['W'][m['tail']]])
    v=(dt@St)%2
    rows=[v] if v.any() else []
    for s in St:
        if len(rows)>=r: break
        from s3_dump import rk
        if rk(np.array(rows+[s]))==len(rows)+1: rows.append(s)
    return np.array(rows[:r],np.uint8),v,L
def build(run):
    """run: list of (k,r). returns equations list [(int row, rhs)], layout dict"""
    ks=[k for k,_ in run]; off=0; lay={}; eqs=[]
    models={}
    for k,r in run:
        m=model(k); S,v,L=tail_space(k,m,r); assert len(S)==r
        cells,nu=system(m,S); models[k]=(m,S,v,L); lay[k]=(off,nu); 
        for key,lst in cells.items():
            for b,(row,rhs) in enumerate(lst): eqs.append([k,key,b,row<<off,rhs])
        off+=nu
    # u variables: batch b in ks (changeable iff b==14 or b+1 in ks), cell (w,ri,h), bit b(0..4 -> word bits 1..5)
    uidx={}
    for b in ks:
        if b==14 or (b+1) in ks:
            for w in range(5):
                for ri in range(2):
                    for h in range(76):
                        for bit in range(5): uidx[(b,w,ri,h,bit)]=off; off+=1
    for e in eqs:
        k,(w,ri,h),bit,row,rhs=e
        for b in (k,k-1):
            if (b,w,ri,h,bit) in uidx: e[3]|=1<<uidx[(b,w,ri,h,bit)]
    return eqs,lay,uidx,models,off
class Elim:
    def __init__(s): s.piv={}
    def red(s,v,b):
        piv=s.piv
        while v:
            p=v.bit_length()-1
            if p in piv:
                pv,pb=piv[p]; v^=pv; b^=pb
            else: return v,b
        return 0,b
    def add(s,v,b):
        v,b=s.red(v,b)
        if v: s.piv[v.bit_length()-1]=(v,b); return True
        return b==0
    def solve(s,n):
        x=0
        for p in sorted(s.piv):
            v,b=s.piv[p]; rest=v^(1<<p)
            if (bin(rest&x).count('1')+b)&1: x|=1<<p
        return x
if __name__=='__main__':
    out=sys.argv[1]; run=[tuple(map(int,a.split(':'))) for a in sys.argv[2:]]
    t0=time.time(); eqs,lay,uidx,models,nvar=build(run); print('vars',nvar,'eqs',len(eqs),'u vars',len(uidx),flush=True)
    E=Elim()
    for k,key,bit,row,rhs in eqs:
        assert E.add(row,rhs), 'loader equations inconsistent even with all cells free'
    print('loader equations in, rank',len(E.piv),round(time.time()-t0,1),flush=True)
    # constraints u=0, bit-level, by decreasing cost amp*2^(bit+1); dead cells never constrained
    import costs; BW=costs.bitweight(); cons=[]
    for (b,w,ri,h,bit),idx in uidx.items():
        a=h*16+(7,14)[ri]
        if DEAD[b][a,w]: continue
        cons.append((BW[b][a,w,bit],b,w,ri,h,bit,idx))
    cons.sort(reverse=True); rej=[]
    for cst,b,w,ri,h,bit,idx in cons:
        if not E.add(1<<idx,0): rej.append((b,w,ri,h,bit,cst))
    print('rejected bit-constraints',len(rej),'time',round(time.time()-t0,1))
    x=E.solve(nvar)
    # check all equations
    for k,key,bit,row,rhs in eqs: assert bin(row&x).count('1')&1==rhs
    # new words
    Wn=T.copy(); nch={}
    for (b,w,ri,h,bit),idx in uidx.items():
        if x>>idx&1:
            a=h*16+(7,14)[ri]; Wn[b][a,w]^=(1<<(bit+1)) | ((1<<6) if bit==4 else 0)
    for b in sorted({u[0] for u in uidx}):
        ch=(Wn[b]!=T[b]); live=ch&~DEAD[b]
        d=((Wn[b][live].astype(int)-T[b][live].astype(int)+64)%128-64)*2*np.pi/128
        print(f'batch {b}: changed words {int(ch.sum())} (dead {int((ch&DEAD[b]).sum())}, live {int(live.sum())}); live: max amp {AMP[b][live].max() if live.any() else 0:.4f} sum amp^2 {(AMP[b][live]**2).sum():.3e} sum amp^2 dtheta^2 {(AMP[b][live]**2*d**2).sum():.3e}')
    sol={}
    for k,r in run:
        off,nu=lay[k]; m,S,v,L=models[k]; N=int((~m['tail']).sum())
        xb=(x>>off)&((1<<nu)-1)
        c=np.array([(xb>>i)&1 for i in range(N*20)],np.uint8).reshape(N,2,2,5)
        g=np.array([(xb>>(N*20+250+i))&1 for i in range(r*152)],np.uint8).reshape(r,2,76)
        sol[k]=dict(c=c,g=g,S=S,v=v,L=L)
    print('cost model:',costs.predict(Wn),' (break-even per -1: 0.0071)')
    pickle.dump(dict(run=run,sol=sol,W=Wn),open(out+'.pkl','wb'))
    print('saved',out+'.pkl')
