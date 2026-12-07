import sys
from fail_ana import *
def bm_trace(seq):
    C = [1]; B = [1]; L = 0; m = 1; b = 1; out = []
    for n in range(len(seq)):
        def dsc(Cp, nn):
            d = seq[nn]
            for i in range(1, len(Cp)):
                if nn - i >= 0: d ^= mul(Cp[i], seq[nn - i])
            return d
        d = dsc(C, n); e = dsc(C, n + 1) if n + 1 < len(seq) else None
        dB = dsc(B, n) if True else None
        out.append((n, d, e, L, list(C), list(B)))
        if d != 0:
            T = C[:]; coef = mul(d, inv(b)); Bs = [0] * m + B
            C = C + [0] * max(0, len(Bs) - len(C))
            for i, bb in enumerate(Bs): C[i] ^= mul(coef, bb)
            if 2 * L <= n: L = n + 1 - L; B = T; b = d; m = 1
            else: m += 1
        else: m += 1
    return out
if __name__ == '__main__':
    for a in sys.argv[2:]:
        bt, s = map(int, a.split(':')); k, pos, val = shot(sys.argv[1], bt, s)
        syn = analyze(k, pos, val)['syn']
        tr = bm_trace(syn)
        pz = [n for (n, d, e, L, C, B) in tr if n < 2 * k - 1 and d == 0 and e == 0]
        ez = [n for (n, d, e, L, C, B) in tr if n < 2 * k - 1 and e == 0]
        # zero coefficients of C at each step (excluding trailing)
        cz = [(n, i) for (n, d, e, L, C, B) in tr if n < 2 * k for i in range(1, L + 1) if i < len(C) and C[i] == 0]
        bz = [(n, i) for (n, d, e, L, C, B) in tr if n < 2 * k for i in range(0, len(B)) if B[i] == 0 and i < len(B) - 1]
        print(f'{a} k={k}: next-disc-with-same-C zero at n={ez}; pair zero {pz}; #C-coef zeros {len(cz)} {cz[:6]}; #B zeros {len(bz)} {bz[:6]}')
