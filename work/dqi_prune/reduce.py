"""reduce.py IN.kmb OUT.kmb: keep only ops that can matter for executed-Toffoli counts / RNG consumption:
PUSH, POP, HMR, R, BIT_*, CCZ/CCX/CSWAP (conditioned or not). Drops NEG/INFO/Z/X/CZ/CX/SWAP. Registers kept.
Used only to screen mean Toffoli count per draw (validated against the full circuit)."""
import sys, struct
import numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/tb_dqi')
import kmb as K
src, dst = sys.argv[1], sys.argv[2]
k = K.read(src)
o = k.ops; base = (o & 0x7F).astype(np.uint8); nq = (o & 0x30) >> 4
keep = (o == 0x81) | (base == 0x01) | (base == 0x50) | (base == 0x12) | ((base >= 0x40) & (base <= 0x42)) | ((o & 0x7C) == 0x30)
keep &= ~((o == 0x06))
isb = ((base >= 0x40) & (base <= 0x42)) | (base == 0x50)
hasc = (o & 0x80) != 0
def sel(classmask, arr):
    idx = np.cumsum(classmask) - 1
    return arr[idx[classmask & keep]]
q3 = [sel(nq == 3, a) for a in k.q3]
q2 = [sel(nq == 2, a) for a in k.q2]
q1 = sel(nq == 1, k.q1)
bt = sel(isb, k.bit_t)
cd = sel(hasc, k.cond)
ops = o[keep]
assert len(q2[0]) == 0
data = np.memmap(src, dtype=np.uint8, mode='r')
head = struct.unpack_from('<IIII', bytes(data[16:32]))
pos = 104; regs = []
while pos < len(data):
    pt, pl = struct.unpack_from('<QQ', bytes(data[pos:pos + 16])); 
    if pt == 0: regs.append(bytes(data[pos:pos + 16 + pl]))
    pos += 16 + pl
with open(dst, 'wb') as f:
    f.write(bytes(data[:16])); f.write(struct.pack('<IIII', *head))
    f.write(struct.pack('<9Q', len(ops), len(q3[0]), 0, len(q1), len(bt), len(cd), 0, 0, 0))
    for r in regs: f.write(r)
    def pk(t, a):
        b = np.ascontiguousarray(a).tobytes(); f.write(struct.pack('<QQ', t, len(b))); f.write(b)
    pk(1, ops); pk(2, q3[0]); pk(3, q3[1]); pk(4, q3[2]); pk(5, q2[0]); pk(6, q2[1]); pk(7, q1); pk(8, bt); pk(9, cd)
    pk(10, np.zeros(0, '<u8')); pk(11, np.zeros(1, '<u8'))
print('kept', int(keep.sum()), 'of', len(o))
