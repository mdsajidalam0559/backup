"""Exact one-flag packing circuit and exhaustive Boolean verification (from the external advisor, 2026-11-15).

Assumptions: k = 8*h + b0 + 2*b1 + 4*b2; y is a 22-bit value.
For k>=1, y has its bottom 2*k bits zero. For k=0, top two bits != 11.
Encoder: 14 Toffolis, 2 clean scratch wires; decoder = reversed list. Not integrated into kickmix.
"""
import json
import numpy as np

g=[]
def x(t): g.append(((),t))
def cx(c,t): g.append(((c,),t))
def ccx(a,b,t): g.append(((a,b),t))
def c3x(a,b,c,t,w):
    ccx(a,b,w); ccx(w,c,t); ccx(a,b,w)
def fred(c,a,b):
    cx(a,b); ccx(c,b,a); cx(a,b)
def low_zero():
    for b in (23,24,25): x(b)
    c3x(23,24,25,26,27)
    for b in (23,24,25): x(b)
low_zero()
ccx(26,22,27)
fred(27,20,0); fred(27,21,1)
cx(27,20); cx(27,21)
ccx(26,22,27)
c3x(26,20,21,22,27)
x(26); fred(26,22,0); x(26)
low_zero()

def apply(a, gates):
    a=a.copy()
    for cs,t in gates:
        m=np.ones(a.shape,dtype=np.uint64)
        for c in cs: m &= (a >> np.uint64(c)) & np.uint64(1)
        a ^= m << np.uint64(t)
    return a

total=0
for k in range(11):
    lim=3*(1<<20) if k==0 else (1<<22)
    step=1 if k==0 else (1<<(2*k))
    for start in range(0,lim,step*131072):
        y=np.arange(start,min(start+step*131072,lim),step,dtype=np.uint64)
        s=y | np.uint64(((k>>3)&1)<<22) | np.uint64((k&7)<<23)
        z=apply(s,g)
        assert np.all(((z>>np.uint64(22))&np.uint64(1))==0)
        assert np.all((z>>np.uint64(26))==0)
        assert np.all(((z>>np.uint64(23))&np.uint64(7))==(k&7))
        assert np.array_equal(apply(z,list(reversed(g))),s)
        total+=len(s)
print(json.dumps({'valid_basis_states_tested':total,'encode_toffolis':sum(len(c)==2 for c,t in g),'encode_cnot':sum(len(c)==1 for c,t in g),'encode_x':sum(len(c)==0 for c,t in g),'roundtrip_toffolis':2*sum(len(c)==2 for c,t in g),'clean_scratch':2,'all_passed':True},indent=2))
