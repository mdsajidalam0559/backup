from s5_common import *
k=int(sys.argv[1]); d=np.load(f'{H}/dec_{k}.npz')
isw=(d['tgt']>=11)&(d['tgt']<46)
fan=d['fan'][isw][:,OUT30]; X=d['X'][isw]; Y=d['Y'][isw]
PV=[]
for x,y,s in zip(X,Y,fan):
    PV.append(np.kron(s,lowpart(x))); PV.append(np.kron(s,lowpart(y)))
PV=np.array(PV)
T=mixed_tensor(k); U=T.reshape(210,-1).T   # 151 x 210 rows = columns of T
rC=rk(U); print('dim C',rC)
N=len(fan)
for m in [10,20,27,30,40,50,60,70,80,90,96]:
    P=PV[:2*m]; rP=rk(P); rCP=rk(np.vstack([P,U]))
    Q=PV[2*(N-m):]; rQ=rk(Q); rCQ=rk(np.vstack([Q,U]))
    print(m,'prefix: dim P',rP,'dim C∩P',rP+rC-rCP,' | suffix: dim',rQ,'dim C∩Q',rQ+rC-rCQ)
