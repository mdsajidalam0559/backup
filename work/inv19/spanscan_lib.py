import numpy as np

def toint(vecs, mask):
    # pack only executed lanes: build python ints from selected bits
    sel = np.unpackbits(mask.view(np.uint8), bitorder='little').astype(bool)
    out = []
    for v in vecs:
        b = np.unpackbits(v.view(np.uint8), bitorder='little')[sel]
        out.append(int.from_bytes(np.packbits(b, bitorder='little').tobytes(), 'little'))
    return out, int(sel.sum())


def in_span(basis_vecs, target):
    piv = {}
    for v in basis_vecs:
        while v:
            hb = v.bit_length() - 1
            if hb in piv:
                v ^= piv[hb]
            else:
                piv[hb] = v
                break
    t = target
    while t:
        hb = t.bit_length() - 1
        if hb not in piv:
            return False
        t ^= piv[hb]
    return True


