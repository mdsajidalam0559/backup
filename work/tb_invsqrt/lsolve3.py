import pickle, numpy as np, itertools
gens=pickle.load(open('gens63b.pkl','rb'))
keys=list(gens); G=np.array(keys,dtype=np.int64)  # n x 63
x=np.arange(1,64)
wset=set([1,2,4,5,6,7]+list(range(16,64)))
w=np.array([1 if v in wset else 0 for v in x],dtype=np.int64)
n=len(G)
for k,g in enumerate(G): print(k, gens[keys[k]], ''.join(map(str,g)))
def gf2_solve(A,b):
    # A: m x 63 rows gens, b: 63 ; return (particular combo or None, nullspace list)
    m=len(A); rows=[(int(''.join(map(str,A[i]%2)),2),1<<i) for i in range(m)]
    basis=[]
    null=[]
    for v,c in rows:
        for p,bv,bc in basis:
            if (v>>p)&1: v^=bv; c^=bc
        if v: basis.append((v.bit_length()-1,v,c))
        else: null.append(c)
    t=int(''.join(map(str,b%2)),2); c=0
    for p,bv,bc in basis:
        if (t>>p)&1: t^=bv; c^=bc
    return (None if t else c), null
def tovec(c,m): return np.array([(c>>i)&1 for i in range(m)],dtype=np.int64)
def solvable_mod4(A,r):
    # exists d (integers) with A^T d == r mod 4 ?
    m=len(A); c0,null=gf2_solve(A,r)
    if c0 is None: return None
    for bits in itertools.product([0,1],repeat=min(len(null),12)):
        c=c0
        for b,nv in zip(bits,null):
            if b: c^=nv
        d=tovec(c,m); rem=(r-d@A)%4
        assert (rem%2==0).all()
        e,_=gf2_solve(A,rem//2)
        if e is not None: return d+2*tovec(e,m)
    return None
best=None
for k in range(0,5):
    for O in itertools.combinations(range(n),k):
        s=G[list(O)].sum(0)%2 if O else np.zeros(63,np.int64)
        if ((s-w)%2).any(): continue
        others=[i for i in range(n) if i not in O]
        for co in itertools.product([1,3,5,7],repeat=k):
            r=(w-(np.array(co)@G[list(O)] if O else 0))%8
            if (r%2).any(): continue
            d=solvable_mod4(G[others],r//2)
            if d is not None:
                print('SOLUTION with',k,'T: odd',list(zip(O,co)),'even 2*d on',[(others[i],int(2*d[i])%8) for i in range(len(others)) if (2*d[i])%8]); best=1; break
        if best: break
    if best: break
print('done', best)
