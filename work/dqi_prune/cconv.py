"""Classical replica of the kit's CONVERT Euclid (exp/convert/convert.py: convert -> bez_solve -> raw_solve) on the
model's synthesized A,B; reports leading coefficients g[-1] at each recursion level (generic case requires nonzero)."""
import sys
import cmodel
from cmodel import M, f
from fail_ana import AL, LG
def frob(p, power): return [int(AL[(int(LG[c]) * power) % 4095]) if c else 0 for c in p]
def levels(pos, val, h=35):
    c = cmodel.case_from(pos, val, h); s = c['syndrome']
    heads = M.extract(M.initial(s, h), h)
    A, B, tail = M.cf_audit.synth(f, M.constants(h)[1], [heads[i:i + 2] for i in range(0, len(heads), 2)])
    B = B + [0] * (36 - len(B)); assert B[35] == 1, B[35:]
    B = frob(B[:35], 2048)
    E = B[::2]; O = B[1::2]
    E = [e ^ f.mul(E[-1], o) for e, o in zip(E[:17], O)] + [E[17]]
    F = O + [1]; G = E[:-1]
    leads = []; gaps = []
    while len(F) > 2:
        a = G[-1]; leads.append(a)
        if a == 0: gaps.append(len(F) - 1)
        ai = f.inv(a) if a else 1
        # quotient of degree 1: F = (q1 x + q0) G + R
        q1 = f.mul(F[-1], ai); T = F[:]
        for i in range(len(G)): T[i + 1] ^= f.mul(q1, G[i])
        q0 = f.mul(T[-2], ai)
        for i in range(len(G)): T[i] ^= f.mul(q0, G[i])
        R = T[:-2]; F, G = G, R
    leads.append(G[-1] if G else None)
    return leads, gaps, len(A), len(B)
if __name__ == '__main__':
    from fail_ana import shot
    for bs in sys.argv[2:]:
        b, s_ = map(int, bs.split(':')); k, pos, val = shot(sys.argv[1], b, s_)
        leads, gaps, la, lb = levels(pos, val)
        print(bs, 'k', k, 'zero leading at levels', gaps, 'n leads', len(leads))
