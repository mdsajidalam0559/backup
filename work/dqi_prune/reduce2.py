"""reduce2.py RED.kmb OUT.kmb: from reduce.py output, drop classical-bit ops and PUSH/POP blocks that cannot affect
which Toffolis execute (backward bit liveness; Toffoli/HMR/R always kept). Screening only; validated vs full circuit."""
import sys, struct
import numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/tb_dqi')
import kmb as K
src, dst = sys.argv[1], sys.argv[2]
k = K.read(src)
o = np.asarray(k.ops); n = len(o); base = o & 0x7F; nq = (o & 0x30) >> 4
isb = ((base >= 0x40) & (base <= 0x42)) | (base == 0x50); hasc = (o & 0x80) != 0
bidx = np.cumsum(isb) - 1; cidx = np.cumsum(hasc) - 1
BT = np.asarray(k.bit_t) & K.ID_MASK; CD = np.asarray(k.cond) & K.ID_MASK
ol = o.tolist(); bl = base.tolist(); bil = bidx.tolist(); cil = cidx.tolist(); BTl = BT.tolist(); CDl = CD.tolist()
live = bytearray(k.num_bits)
keep = bytearray(n)
# reverse pass; stack entries: [needed_flag] for open blocks (opened at POP in reverse)
stk = []; popidx = []
for i in range(n - 1, -1, -1):
    op = ol[i]; b = bl[i]
    if op == 0x81:  # PUSH closes block in reverse
        need = stk.pop(); pi = popidx.pop()
        if need:
            keep[i] = 1; keep[pi] = 1; live[CDl[cil[i]]] = 1
            if stk: stk[-1] = True
        continue
    if b == 0x01: stk.append(False); popidx.append(i); continue
    cond = CDl[cil[i]] if op & 0x80 else -1
    ess = (op & 0x7C) == 0x30 or b == 0x50 or b == 0x12
    need = ess
    if 0x40 <= b <= 0x42:
        t = BTl[bil[i]]
        need = live[t] == 1
        if need and b != 0x42 and cond < 0 and not stk: live[t] = 0
    elif b == 0x50:
        t = BTl[bil[i]]
        if cond < 0 and not stk: live[t] = 0
    if need:
        keep[i] = 1
        if cond >= 0: live[cond] = 1
        if stk: stk[-1] = True
keep = np.frombuffer(bytes(keep), dtype=np.uint8).astype(bool)
def sel(classmask, arr):
    idx = np.cumsum(classmask) - 1
    return np.asarray(arr)[idx[classmask & keep]]
q3 = [sel(nq == 3, a) for a in k.q3]; q1 = sel(nq == 1, k.q1); bt = sel(isb, k.bit_t); cd = sel(hasc, k.cond); ops = o[keep]
data = np.memmap(src, dtype=np.uint8, mode='r')
head = struct.unpack_from('<IIII', bytes(data[16:32]))
pos = 104; regs = []
while pos < len(data):
    pt, pl = struct.unpack_from('<QQ', bytes(data[pos:pos + 16]))
    if pt == 0: regs.append(bytes(data[pos:pos + 16 + pl]))
    pos += 16 + pl
with open(dst, 'wb') as f:
    f.write(bytes(data[:16])); f.write(struct.pack('<IIII', *head))
    f.write(struct.pack('<9Q', len(ops), len(q3[0]), 0, len(q1), len(bt), len(cd), 0, 0, 0))
    for r in regs: f.write(r)
    def pk(t, a):
        bb = np.ascontiguousarray(a).tobytes(); f.write(struct.pack('<QQ', t, len(bb))); f.write(bb)
    pk(1, ops); pk(2, q3[0]); pk(3, q3[1]); pk(4, q3[2]); pk(5, np.zeros(0, '<u4')); pk(6, np.zeros(0, '<u4')); pk(7, q1); pk(8, bt); pk(9, cd)
    pk(10, np.zeros(0, '<u8')); pk(11, np.zeros(1, '<u8'))
print('kept', int(keep.sum()), 'of', n)
