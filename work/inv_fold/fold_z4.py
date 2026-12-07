#!/usr/bin/env python3
"""fold_z4.py -- Z_4 module test for phase folding.

Realizable Clifford phases (units of pi/2, mod 4), restricted to lanes where the gadget condition c = 1:
    M = sum over top-level moments t in [lo, hi) of   Z4-span{ w_i(t), 1 }  +  2 * GF2-span{ w_i(t) w_j(t) }
Targets per gadget:
    CS  : p = a*b (the T-pair product)                 -> can the conditional CS be replaced by Cliffords?
    FULL: 2*v*p (gadgets 1,2: S(v) . CCX . S^dag(v^p) . CS) -> can the whole conditional fix-up be Clifford?
Z4 vectors are (lo, hi) pairs of Python ints over lanes.

usage: fold_z4.py LO HI [NL]
"""
import sys
import time

from lanesim import LaneSim, sim, popc

LO, HI = int(sys.argv[1]), int(sys.argv[2])
NL = int(sys.argv[3]) if len(sys.argv) > 3 else 8192
INBLOCK = int(sys.argv[4]) if len(sys.argv) > 4 else 1
hdr, ops = sim.parse('/home/sajid/Work/google_quantum_ai/work/inv_fold/v9.kmx')

# 0-based op indices.  a, b = the two wires of the CS (value at the given op, inside the gadget block).
GAD = {1: dict(s=32660, a=(32661, 13), b=(32662, 14), v=(32660, 5)),
       2: dict(s=34339, a=(34340, 20), b=(34341, 26), v=(34339, 13)),
       3: dict(s=35285, a=(35288, 26), b=(35289, 13), v=None)}


class Z4Basis:
    def __init__(self, C):
        self.C = C
        self.odd = {}   # pivot -> (lo, hi) with lo bit at pivot = 1, pivot = top bit of lo
        self.even = {}  # GF2 basis of half the even part
        self.rank_odd = 0
        self.rank_even = 0

    @staticmethod
    def add(a, b):
        return (a[0] ^ b[0], a[1] ^ b[1] ^ (a[0] & b[0]))

    @staticmethod
    def neg(a):
        return (a[0], a[1] ^ a[0])

    def reduce_even(self, g, insert):
        while g:
            p = g.bit_length() - 1
            b = self.even.get(p)
            if b is None:
                if insert:
                    self.even[p] = g
                    self.rank_even += 1
                return g
            g ^= b
        return 0

    def reduce(self, f, insert):
        lo, hi = f
        while lo:
            p = lo.bit_length() - 1
            b = self.odd.get(p)
            if b is None:
                if insert:
                    if (hi >> p) & 1:  # entry 3 -> negate to make it 1
                        lo, hi = lo, hi ^ lo
                    self.odd[p] = (lo, hi)
                    self.rank_odd += 1
                    self.reduce_even(lo, True)
                return (lo, hi)
            # subtract f[p] * b, f[p] in {1, 3}
            if (hi >> p) & 1:      # f[p] = 3 -> add b
                lo, hi = self.add((lo, hi), b)
            else:                  # f[p] = 1 -> subtract b
                lo, hi = self.add((lo, hi), self.neg(b))
        r = self.reduce_even(hi, insert)
        return (0, r)

    def insert(self, f):
        self.reduce((f[0] & self.C, f[1] & self.C), True)

    def member(self, f):
        r = self.reduce((f[0] & self.C, f[1] & self.C), False)
        return r == (0, 0)


CTRL = {}


def main():
    s = LaneSim(nl=NL)
    tg = {}
    last = max(max(g['a'][0], g['b'][0]) for g in GAD.values())
    for i, op in enumerate(ops[:last + 2]):
        for k, g in GAD.items():
            if i == g['s']:
                tg[k] = dict(c=s.mask(op), v=s.W[g['v'][1]] if g['v'] else None)
            if i == g['a'][0]:
                tg[k]['a'] = s.W[g['a'][1]]
            if i == g['b'][0]:
                tg[k]['b'] = s.W[g['b'][1]]
        if i == 32660:
            CTRL['x1'] = s.W[5] & s.W[16]
        if i == 32678:
            CTRL['x2'] = s.W[5] & s.W[14]
        if i == 34000:
            CTRL['x3'] = s.W[3] ^ s.W[7]
        s.step(op, i)
    bases = {}
    for k, d in tg.items():
        d['p'] = d['a'] & d['b'] & d['c']
        bases[k] = Z4Basis(d['c'])
        print('gadget', k, 'P(c)=%.3f P(p|c)=%.3f' % (popc(d['c']) / s.n, popc(d['p']) / popc(d['c'])))

    s = LaneSim(nl=NL)
    t0 = time.time()
    seen = {k: (set(), set(), set()) for k in bases}
    nmom = 0
    for i, op in enumerate(ops):
        if i >= HI:
            break
        if i >= LO:
            m = s.stack[-1]
            acc = [k for k, B in bases.items() if len(s.stack) == 1 or (INBLOCK and (m & B.C) == B.C)]
            if acc:
                nmom += 1
                W = s.W
                key = tuple(W[:37])
                for k in acc:
                    B = bases[k]
                    sl, sp, sq = seen[k]
                    if key in sq:
                        continue
                    sq.add(key)
                    vals = [w & B.C for w in key] + [B.C]
                    for a in range(38):
                        va = vals[a]
                        if va and va not in sl:
                            sl.add(va)
                            B.insert((va, 0))
                    for a in range(37):
                        va = vals[a]
                        for b in range(a + 1, 37):
                            pr = va & vals[b]
                            if pr and pr not in sp:
                                sp.add(pr)
                                B.insert((0, pr))
        s.step(op, i)
        if i % 5000 == 0 and i >= LO:
            print('  op %d moments %d ranks %s [%.0fs]' % (i, nmom, [(B.rank_odd, B.rank_even) for B in bases.values()],
                                                           time.time() - t0), flush=True)
    for k, d in tg.items():
        B = bases[k]
        cs = B.member((d['p'], 0))
        full = B.member((0, d['v'] & d['p'] & d['c'])) if d['v'] is not None else None
        print('gadget %d: rank odd %d even %d of %d c-lanes; CS target %s; FULL target %s' % (
            k, B.rank_odd, B.rank_even, popc(d['c']), cs, full), flush=True)
        print('   controls: 2*(x1^x2) %s, 2*x1*x2-ish %s, x3+2*x1 %s' % (
            B.member((0, CTRL['x1'] ^ CTRL['x2'])), B.member((0, CTRL['x1'] & CTRL['x2'] & CTRL['x3'])),
            B.member((CTRL['x3'], CTRL['x1']))))


main()
