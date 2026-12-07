import ls2, numpy as np, sys
ops=ls2.load()
xs=[int(a) for a in sys.argv[2:]] or [1234567]
step=int(sys.argv[1])
s=ls2.LS(xs)
tof=0
for i,op in enumerate(ops):
    if i%step==0:
        row=''.join('1' if s.W[w]&1 else '.' for w in range(37))
        print('%6d tof%5d %s'%(i,tof,row))
    if op[0] in('CCX','CCZ','CSWAP'): tof+=1
    s.step(op,i)
