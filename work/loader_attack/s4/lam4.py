import sys,os; sys.path.insert(0,'/home/sajid/Work/google_quantum_ai/work/loader_attack'); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from rows4 import *
DEAD=np.load(f'{HERE}/dead15.npy')
for k in map(int,sys.argv[1:]):
    m=model(k); St,dt,v,L=tail_space(k,m,0); L=L[0]
    print(k,'lambda support size',L.sum(),'lambda_76',L[76],'tail fan',St.tolist(),'defects',dt.ravel().tolist())
    print('   block76 dead (batch k):',DEAD[k][1216:1219].astype(int).tolist(),' batch k-1:',DEAD[k-1][1216:1219].astype(int).tolist())
    # how many blocks h with lambda_h=1 have all 14 normal rows dead for some word
    for b in (k,):
        cnt=[]
        for w in range(5):
            c=0
            for h in range(76):
                if L[h] and DEAD[b][h*16+np.array([l for l in range(16) if l not in (7,14)]),w].all(): c+=1
            cnt.append(c)
        print('   blocks with lambda=1 and all normal rows dead in batch',b,'per word',cnt)
