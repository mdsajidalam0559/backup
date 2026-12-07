import random, sys
random.seed(int(sys.argv[1]))
N=64
X=[[ (x>>i)&1 for x in range(N)] for i in range(6)]
def lin(ws):
    m=[random.randint(0,1) for _ in ws]; c=random.randint(0,1)
    out=[c]*N
    for mi,w in zip(m,ws):
        if mi: out=[a^b for a,b in zip(out,w)]
    return out
a1=[a&b for a,b in zip(lin(X),lin(X))]
W=X+[a1]
a2=[a&b for a,b in zip(lin(W),lin(W))]
W2=W+[a2]
t=[a&b&c for a,b,c in zip(lin(W2),lin(W2),lin(W2))]
f=t[:]
for i in range(len(W2)):
    for j in range(i,len(W2)):
        if random.random()<0.5: f=[a^(b&c) for a,b,c in zip(f,W2[i],W2[j])]
print(''.join(map(str,f)))
