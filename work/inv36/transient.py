import numpy as np, sim, collections
h,ops=sim.parse('base_c.kmx'); busy=np.load('busy_c.npy'); n=len(ops)
B=np.array([[(int(v)>>q)&1 for q in range(37)] for v in busy],np.int8)
cnt=B.sum(1); peak=cnt==37
# busy span length for each (t,q)
span=np.zeros((n,37),np.int32)
for q in range(37):
    col=B[:,q]; i=0
    while i<n:
        if col[i]:
            j=i
            while j+1<n and col[j+1]: j+=1
            span[i:j+1,q]=j-i+1; i=j+1
        else: i+=1
for L in (50,200,1000):
    tr=((span<L)&(B==1)).sum(1)
    c=collections.Counter(tr[peak]); print('L',L,'transients at peak ops:',sorted(c.items()))
tr=((span<200)&(B==1)).sum(1)
for k in range(0,n,2000):
    s=slice(k,k+2000); p=peak[s]
    if p.any(): print(k,'peak ops',p.sum(),'min transients(<200) at peaks',tr[s][p].min(),'mean %.2f'%tr[s][p].mean(), 'long-lived(>=1000) mean %.1f'%(((span[s]>=1000)&(B[s]==1)).sum(1)[p].mean()))
