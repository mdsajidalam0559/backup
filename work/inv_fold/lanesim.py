#!/usr/bin/env python3
"""lanesim.py -- sampled-lane simulator for the 37-q invsqrt kmx.

Each lane = (x, independent random HMR outcomes).  Wire / bit / mask values are Python ints (bit i = lane i).
Phase is tracked per lane as an integer multiple of pi/4 (mod 8) for Clifford+T angles only; rotations are recorded
but not accumulated.  Bits are also tracked symbolically as XOR-sets of HMR event indices (None if non-linear).

Used by the phase-folding analysis (fold_*.py).
"""
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/inv37')
import sim  # noqa: E402  (parse, op_text, write_kmx)

NXMAX = 3133452


class LaneSim:
    def __init__(self, nl=2048, seed=7, nsmall=256, xs=None):
        rng = np.random.default_rng(seed)
        if xs is None:
            xs = np.unique(np.concatenate([np.arange(1, nsmall + 1),
                                           rng.choice(NXMAX, nl - nsmall, replace=False) + 1]))
        self.xs = xs
        self.n = len(xs)
        self.ones = (1 << self.n) - 1
        self.rng = np.random.default_rng(seed + 1000)
        self.W = [0] * 64
        for j in range(22):
            b = ((xs >> j) & 1).astype(np.uint8)
            self.W[j] = int.from_bytes(np.packbits(b, bitorder='little').tobytes(), 'little')
        self.bits = {}
        self.bsym = {}
        self.stack = [self.ones]
        self.csym = [frozenset()]  # list of symbolic conditions (each a frozenset XOR) on the stack
        self.ph = [0] * 8  # ph[k] = lanes where phase bit k (of pi/4 units, 3 bits) ... use per-lane array instead
        self.phase = np.zeros(self.n, np.int64)  # pi/4 units mod 8
        self.hmr_count = 0
        self.hmr_time = {}   # event id -> op index
        self.tof = 0

    def rand(self):
        return int.from_bytes(self.rng.integers(0, 256, (self.n + 7) // 8, dtype=np.uint8).tobytes(), 'little') & self.ones

    def bit(self, b):
        return self.bits.get(b, 0)

    def mask(self, op):
        m = self.stack[-1]
        if op[3] is not None and op[0] != 'PUSH_CONDITION':
            m &= self.bit(op[3])
        return m

    def addphase(self, lanes_int, k):
        """add k (pi/4 units) on lanes set in lanes_int"""
        if not lanes_int or k % 8 == 0:
            return
        arr = np.frombuffer(lanes_int.to_bytes((self.n + 7) // 8, 'little'), np.uint8)
        b = np.unpackbits(arr, bitorder='little')[:self.n].astype(np.int64)
        self.phase = (self.phase + k * b) % 8

    def step(self, op, i=None):
        W = self.W
        name, qs = op[0], op[1]
        if name == 'PUSH_CONDITION':
            self.stack.append(self.stack[-1] & self.bit(op[3]))
            self.csym.append(self.bsym.get(op[3], frozenset()))
            return
        if name == 'POP_CONDITION':
            self.stack.pop()
            self.csym.pop()
            return
        m = self.mask(op)
        if name == 'CX':
            W[qs[1]] ^= W[qs[0]] & m
        elif name == 'X':
            W[qs[0]] ^= m
        elif name == 'CCX':
            W[qs[2]] ^= W[qs[0]] & W[qs[1]] & m
        elif name == 'CZ':
            self.addphase(W[qs[0]] & W[qs[1]] & m, 4)
        elif name == 'Z':
            self.addphase(W[qs[0]] & m, 4)
        elif name == 'CCZ':
            self.addphase(W[qs[0]] & W[qs[1]] & W[qs[2]] & m, 4)
        elif name == 'CSWAP':
            d = W[qs[0]] & (W[qs[1]] ^ W[qs[2]]) & m
            W[qs[1]] ^= d
            W[qs[2]] ^= d
        elif name == 'SWAP':
            d = (W[qs[0]] ^ W[qs[1]]) & m
            W[qs[0]] ^= d
            W[qs[1]] ^= d
        elif name == 'HMR':
            r = self.rand() & m
            b = self.bit(op[2])
            self.bits[op[2]] = (b & ~m) | r
            ev = self.hmr_count
            self.hmr_count += 1
            self.hmr_time[ev] = i
            # symbolic: only exact if unconditional
            if len(self.stack) == 1 and op[3] is None:
                self.bsym[op[2]] = frozenset([ev])
            else:
                self.bsym[op[2]] = None
            self.addphase(W[qs[0]] & r, 4)
            W[qs[0]] &= ~m
        elif name == 'R':
            W[qs[0]] &= ~m
        elif name == 'NEG':
            self.addphase(m, 4)
        elif name in ('BIT_INVERT', 'BIT_STORE0', 'BIT_STORE1'):
            b = op[2]
            if name == 'BIT_INVERT':
                self.bits[b] = self.bit(b) ^ m
            elif name == 'BIT_STORE0':
                self.bits[b] = self.bit(b) & ~m
            else:
                self.bits[b] = self.bit(b) | m
            # symbolic
            uncond_ctx = len(self.stack) == 1
            if name == 'BIT_STORE0' and uncond_ctx and op[3] is None:
                self.bsym[b] = frozenset()
            elif name == 'BIT_INVERT' and uncond_ctx and op[3] is not None:
                a, c = self.bsym.get(b, frozenset()), self.bsym.get(op[3], frozenset())
                self.bsym[b] = None if (a is None or c is None) else (a ^ c)
            elif name == 'BIT_INVERT' and uncond_ctx and op[3] is None:
                self.bsym[b] = None
            else:
                self.bsym[b] = None
        elif name == 'Z_POW':
            a = op[4]
            k = a * 4  # pi/4 units
            if k.denominator == 1:
                self.addphase(W[qs[0]] & m, int(k) % 8)
        else:
            raise ValueError(name)
        if name in ('CCX', 'CCZ', 'CSWAP'):
            self.tof += bin(m).count('1')


def zclass(a):
    if a % Fraction(1, 2) == 0:
        return 'clifford'
    if a % Fraction(1, 4) == 0:
        return 't'
    return 'rotation'


def popc(v):
    return bin(v).count('1')
