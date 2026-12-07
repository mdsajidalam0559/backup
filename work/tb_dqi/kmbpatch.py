"""kmbpatch.py: splice replacement op lists into a .kmb (streaming, memmap; no kickmix).

patch(in_path, out_path, patches) with patches = sorted list of (A, B, newops): ops [A, B) are replaced by newops,
each newop = (name, args, cond) in dump.gen format: args = tuple of ('q', id) / ('b', id); cond = bit id or None.
PUSH_CONDITION: ('PUSH_CONDITION', (), bitid). Tags inside replaced ranges are not supported (asserted).
"""
import struct
import numpy as np
import kmb as K

OPC = {'NEG': 0x00, 'POP_CONDITION': 0x01, 'Z': 0x10, 'X': 0x11, 'R': 0x12, 'CZ': 0x20, 'CX': 0x21, 'SWAP': 0x22,
       'CCZ': 0x30, 'CCX': 0x31, 'CSWAP': 0x32, 'BIT_STORE0': 0x40, 'BIT_STORE1': 0x41, 'BIT_INVERT': 0x42, 'HMR': 0x50}


def encode(newops):
    ops, q3, q2, q1, bt, cd = [], [[], [], []], [[], []], [], [], []
    for name, args, cond in newops:
        if name == 'PUSH_CONDITION':
            ops.append(0x81); cd.append(cond); continue
        o = OPC[name]
        qs = [v for t, v in args if t == 'q']; bs = [v for t, v in args if t == 'b']
        nq = (o & 0x30) >> 4
        assert len(qs) == nq, (name, args)
        if nq == 3:
            for j in range(3): q3[j].append(qs[j])
        elif nq == 2:
            for j in range(2): q2[j].append(qs[j])
        elif nq == 1:
            q1.append(qs[0])
        if 0x40 <= o <= 0x42 or o == 0x50:
            assert len(bs) == 1; bt.append(bs[0])
        if cond is not None:
            o |= 0x80; cd.append(cond)
        ops.append(o)
    u = lambda x: np.array(x, dtype='<u4')
    return (np.array(ops, dtype=np.uint8), [u(a) for a in q3], [u(a) for a in q2], u(q1), u(bt), u(cd))


def class_counts(ops, a, b):
    o = ops[a:b]
    nq = (o & 0x30) >> 4
    base = o & 0x7F
    return np.array([np.count_nonzero(nq == 3), np.count_nonzero(nq == 2), np.count_nonzero(nq == 1),
                     np.count_nonzero(((base >= 0x40) & (base <= 0x42)) | (base == 0x50)),
                     np.count_nonzero(o & 0x80), np.count_nonzero(o == 0x06)], dtype=np.int64)


def patch(in_path, out_path, patches):
    k = K.read(in_path)
    ops = k.ops
    n = len(ops)
    bounds = sorted({0, n} | {p[0] for p in patches} | {p[1] for p in patches})
    cum = {0: np.zeros(6, dtype=np.int64)}
    acc = np.zeros(6, dtype=np.int64)
    for x, y in zip(bounds[:-1], bounds[1:]):
        acc = acc + class_counts(ops, x, y)
        cum[y] = acc.copy()
    # segments: list of ('old', a, b) or ('new', enc)
    segs, last = [], 0
    for a, b, newops in patches:
        assert a >= last
        assert cum[b][5] == cum[a][5], 'tag inside replaced range'
        segs.append(('old', last, a)); segs.append(('new', encode(newops))); last = b
    segs.append(('old', last, n))
    # arrays per packet: (packet type, source array, class column, accessor for new)
    src = {1: (ops, None), 2: (k.q3[0], 0), 3: (k.q3[1], 0), 4: (k.q3[2], 0), 5: (k.q2[0], 1), 6: (k.q2[1], 1),
           7: (k.q1, 2), 8: (k.bit_t, 3), 9: (k.cond, 4)}

    def new_part(ptype, enc):
        e_ops, e_q3, e_q2, e_q1, e_bt, e_cd = enc
        return {1: e_ops, 2: e_q3[0], 3: e_q3[1], 4: e_q3[2], 5: e_q2[0], 6: e_q2[1], 7: e_q1, 8: e_bt, 9: e_cd}[ptype]

    def parts(ptype):
        arr, col = src[ptype]
        for s in segs:
            if s[0] == 'old':
                a, b = s[1], s[2]
                if col is None:
                    yield arr[a:b]
                else:
                    yield arr[cum[a][col]:cum[b][col]]
            else:
                yield new_part(ptype, s[1])

    lens = {pt: sum(len(p) * p.itemsize for p in parts(pt)) for pt in src}
    data = np.memmap(in_path, dtype=np.uint8, mode='r')
    head = bytes(data[16:32])
    counts = list(struct.unpack('<9Q', bytes(data[32:104])))
    counts[0] = lens[1]; counts[1] = lens[2] // 4; counts[2] = lens[5] // 4; counts[3] = lens[7] // 4
    counts[4] = lens[8] // 4; counts[5] = lens[9] // 4
    with open(out_path, 'wb') as f:
        f.write(bytes(data[:16])); f.write(head); f.write(struct.pack('<9Q', *counts))
        pos = 104
        while pos < len(data):
            ptype, plen = struct.unpack('<QQ', bytes(data[pos:pos + 16]))
            if ptype in src:
                f.write(struct.pack('<QQ', ptype, lens[ptype]))
                for p in parts(ptype):
                    f.write(np.ascontiguousarray(p).tobytes())
            else:
                f.write(bytes(data[pos:pos + 16 + plen]))
            pos += 16 + plen
