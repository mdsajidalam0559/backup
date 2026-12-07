"""Session 5: extract restart loader k (v15 stage). Simulate all 2048 addresses (carriers extended as l mod 16 funcs).
Saves s5/x_k.npz: per CCX: tgt, pos, X, Y (2048 truth tables operand1/2), P (product), and per-op live state."""
import sys,os; sys.path.insert(0,'/home/sajid/Work/google_quantum_ai/work/loader_attack')
from lib import *
D15=f"{ROOT}/work/v15/stage/dfthcsos"
H=os.path.dirname(os.path.abspath(__file__))
W=np.load(f'{H}/../s4/table_words15.npy')
A=np.arange(2048)
def carrier(j):
    a0,a1,a2,a3=[(A>>i)&1 for i in range(4)]
    return [a0&a1,a0&a2,a1&a2,a0&a3,a1&a3][j].astype(bool)
def run(k, d=D15, carriers=True):
    c=load(k,d); ops=parse(c); nq=c.num_qubits
    v=np.zeros((nq,2048),bool)
    for i in range(11): v[i]=(A>>i)&1
    if carriers and k>0:
        for j in range(5): v[11+j*7+6]=carrier(j)   # bit5=0, bit6=carrier (bit5^bit6 = carrier)
    P=[]
    def tr(i,g,a,v):
        if g=='CCX': P.append((a[2],a[0],a[1], v[a[0]].copy(), v[a[1]].copy(), i))
    v=simulate(ops,v,tr)
    return c,ops,P,v
if __name__=='__main__':
    for k in map(int,sys.argv[1:]):
        c,ops,P,v=run(k)
        np.savez_compressed(f'{H}/x_{k}.npz',tgt=np.array([p[0] for p in P]),c1=np.array([p[1] for p in P]),c2=np.array([p[2] for p in P]),
            X=np.array([p[3] for p in P]),Y=np.array([p[4] for p in P]),pos=np.array([p[5] for p in P]),
            out=v[11:46].copy())
        print(k,len(P))
