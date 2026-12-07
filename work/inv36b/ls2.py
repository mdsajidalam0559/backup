"""ls2.py -- zero-outcome sampled-lane simulator (python ints), canonical frame helper."""
import numpy as np, sim
class LS:
    def __init__(self, xs, nq=37, mode='zero', seed=1):
        self.xs=np.asarray(xs,dtype=np.int64); self.n=len(xs); self.ones=(1<<self.n)-1
        self.W=[0]*nq
        for j in range(22):
            b=((self.xs>>j)&1).astype(np.uint8)
            self.W[j]=int.from_bytes(np.packbits(b,bitorder='little').tobytes(),'little')
        self.bits={}; self.stack=[self.ones]; self.mode=mode; self.rng=np.random.default_rng(seed)
        self.P=0; self.rots=[]
    def outcome(self):
        if self.mode=='zero': return 0
        if self.mode=='one': return self.ones
        return int.from_bytes(self.rng.integers(0,256,(self.n+7)//8,dtype=np.uint8).tobytes(),'little')&self.ones
    def step(self, op, i=None):
        W=self.W; name,qs=op[0],op[1]
        if name=='PUSH_CONDITION':
            self.stack.append(self.stack[-1]&self.bits.get(op[3],0)); return
        if name=='POP_CONDITION':
            self.stack.pop(); return
        m=self.stack[-1]
        if op[3] is not None: m&=self.bits.get(op[3],0)
        if name=='CX': W[qs[1]]^=W[qs[0]]&m
        elif name=='X': W[qs[0]]^=m
        elif name=='CCX': W[qs[2]]^=W[qs[0]]&W[qs[1]]&m
        elif name=='CZ': self.P^=W[qs[0]]&W[qs[1]]&m
        elif name=='Z': self.P^=W[qs[0]]&m
        elif name=='CCZ': self.P^=W[qs[0]]&W[qs[1]]&W[qs[2]]&m
        elif name in('CSWAP',):
            d=W[qs[0]]&(W[qs[1]]^W[qs[2]])&m; W[qs[1]]^=d; W[qs[2]]^=d
        elif name=='SWAP':
            d=(W[qs[0]]^W[qs[1]])&m; W[qs[0]]^=d; W[qs[1]]^=d
        elif name=='HMR':
            r=self.outcome()&m; b=self.bits.get(op[2],0)
            self.bits[op[2]]=(b&~m)|r; self.P^=W[qs[0]]&r; W[qs[0]]&=~m
        elif name=='NEG': self.P^=m
        elif name=='BIT_INVERT': self.bits[op[2]]=self.bits.get(op[2],0)^m
        elif name=='BIT_STORE0': self.bits[op[2]]=self.bits.get(op[2],0)&~m
        elif name=='BIT_STORE1': self.bits[op[2]]=self.bits.get(op[2],0)|m
        elif name=='Z_POW': self.rots.append((i,qs[0],op[4],W[qs[0]]&m))
        else: raise ValueError(name)
    def lane(self, v):
        """int -> np uint8 array per lane"""
        return np.unpackbits(np.frombuffer(v.to_bytes((self.n+7)//8,'little'),dtype=np.uint8),bitorder='little')[:self.n]
    def vals(self, wires):
        r=np.zeros(self.n,dtype=np.int64)
        for j,w in enumerate(wires): r|=self.lane(self.W[w]).astype(np.int64)<<j
        return r
def load(path='cur_c.kmx'):
    h,ops=sim.parse(path); return ops
