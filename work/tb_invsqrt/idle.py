import sim, sys, numpy as np, pickle, re, ast
h,ops=sim.parse(sys.argv[1])
s=sim.Sim(39,'rand',1)
n=len(ops)
free=np.zeros((n,39),bool)  # wire free (zero, unreferenced) at op k
for k,op in enumerate(ops):
    z=[not (s.S[w]&sim.PADMASK).any() for w in range(39)]
    s.step(op)
    for w in range(39):
        if z[w] and w not in op[1] and not (s.S[w]&sim.PADMASK).any():
            free[k,w]=True
np.save('free.npy',free)
# prefix counts for interval queries
cum=np.vstack([np.zeros((1,39),int),np.cumsum(free,axis=0)])
pickle.dump(cum,open('freecum.pkl','wb'))
print('ops with >=1 free wire', int((free.sum(1)>0).sum()), 'of', n)
