"""Infer the GF(2) word-code relations of a coded dfthcsos angle table (read-only analysis)."""
import sys, numpy as np
W = np.load(sys.argv[1])['angle_words'].astype(np.int64)
A = len(W); NH = -(-A // 16); NHB = (NH - 1).bit_length()
real = np.zeros(NH * 16, bool); real[:A] = True

def anf_full(bits):
    f = np.zeros(NH * 16, np.uint8); f[:A] = bits
    f = f.reshape(NH, 16).copy()
    for b in range(4):
        for l in range(16):
            if l & (1 << b): f[:, l] ^= f[:, l ^ (1 << b)]
    for b in range(NHB):
        for h in range(NH):
            if h & (1 << b): f[h] ^= f[h ^ (1 << b)]
    return f  # coefficients c[h', l']

def classify(bits):
    """Return dict of which code classes the function satisfies (determined coefficients only)."""
    c = anf_full(bits)
    det = np.ones((NH, 16), bool); r = A - 16 * (NH - 1); det[NH - 1, r:] = False
    deg = np.array([bin(l).count('1') for l in range(16)])
    out = {}
    out['const'] = not c[:, 1:][det[:, 1:]].any() and not c[1:, 0][det[1:, 0]].any()
    out['affine_low_perblock'] = not c[:, deg >= 2][det[:, deg >= 2]].any()       # A(h)+sum l_i B_i(h)
    out['affine_low+sharedC'] = not c[1:, deg >= 2][det[1:, deg >= 2]].any()      # + C(l)
    out['quad_low_perblock'] = not c[:, deg >= 3][det[:, deg >= 3]].any()
    out['quad_low+sharedcubic'] = not c[1:, deg >= 3][det[1:, deg >= 3]].any()
    return out

def summarize(name, fn):
    res = {}
    for t in range(75):
        cl = classify(fn(t))
        for k, v in cl.items(): res.setdefault(k, []).append(v)
    print(name, {k: ''.join('1' if x else '.' for x in v) for k, v in res.items()})

def summarize_batch(name, fn):
    res = {}
    for b in range(15):
        cl = classify(fn(b))
        for k, v in cl.items(): res.setdefault(k, []).append(v)
    print(name, {k: ''.join('1' if x else '.' for x in v) for k, v in res.items()})

D = W.copy(); D[:, 5:] ^= W[:, :-5]   # loader delta (batch k xor batch k-1)
for bit in range(8):
    summarize(f'word bit{bit}', lambda t: (W[:, t] >> bit) & 1)
for bit in range(8):
    summarize(f'delta bit{bit}', lambda t: (D[:, t] >> bit) & 1)
summarize('word helper b7^b6', lambda t: ((W[:, t] >> 7) ^ (W[:, t] >> 6)) & 1)
summarize('delta helper b7^b6', lambda t: ((D[:, t] >> 7) ^ (D[:, t] >> 6)) & 1)
for bit in range(8):
    summarize_batch(f'batchXOR word bit{bit}', lambda b: np.bitwise_xor.reduce((W[:, 5*b:5*b+5] >> bit) & 1, axis=1))
for bit in range(8):
    summarize_batch(f'batchXOR delta bit{bit}', lambda b: np.bitwise_xor.reduce((D[:, 5*b:5*b+5] >> bit) & 1, axis=1))
print('A', A, 'NH', NH)
print('helper==0 fraction per column', np.round([np.mean((((W[:, t] >> 7) ^ (W[:, t] >> 6)) & 1) == 0) for t in range(75)], 2))
