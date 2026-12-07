import numpy as np
def load(p='runs/exec4.bin'):
    f=open(p,'rb'); nt=int(np.fromfile(f,'<i8',1)[0])
    ex=np.fromfile(f,'<u8',nt); fi=np.fromfile(f,'<u8',nt); op=np.fromfile(f,'<i8',nt); ns=int(np.fromfile(f,'<i8',1)[0])
    return ex/ns, fi/ns, op, ns
