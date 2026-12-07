#!/usr/bin/env python3
"""sim.py -- exact all-input bit-sliced simulator / equivalence checker for the 39-qubit invsqrt kmx.

Every wire, classical bit and condition mask is a vector of NX bits (lane i = input x = i+1), so HMR outcomes are
PER LANE (modes: zero, one, rand with seed).  Phase tracking: Z-type phases as an XOR bit vector P, rotations
(Z_POW) accumulated as uint64 units of 2^-64 turn per lane, exactly as the official verifier rounds them.

  check BASE.kmx NEW.kmx      base with outcomes 0; NEW with outcomes zero, one, rand seeds 1,2,3:
                              x restored, every other wire 0, total phase == base phase on every input,
                              plus mean Toffoli-like a shot (random-outcome modes).
"""
import sys
import time
from fractions import Fraction

import numpy as np

NX = 3133452
W = (NX + 63) // 64
ONES = np.uint64(0xFFFFFFFFFFFFFFFF)
PADMASK = np.zeros(W, np.uint64)
PADMASK[:] = ONES
PADMASK[-1] = np.uint64((1 << (NX - 64 * (W - 1))) - 1)
MASK64 = (1 << 64) - 1


def half_turns_to_units(ht):
    n, d = ht.as_integer_ratio()
    return (((n << 64) // d + 1) >> 1) & MASK64


def parse(path):
    header, ops = [], []
    for line in open(path):
        s = line.split('#')[0].strip()
        if not s:
            continue
        tok = s.split()
        if tok[0] in ('REGISTER', 'APPEND_TO_REGISTER'):
            header.append(s)
            continue
        cond = None
        if 'if' in tok:
            i = tok.index('if')
            cond = int(tok[i + 1][1:])
            tok = tok[:i]
        qs, bit, ang = [], None, None
        for t in tok[1:]:
            if t[0] == 'q':
                qs.append(int(t[1:]))
            elif t[0] == 'b':
                bit = int(t[1:])
            else:
                ang = Fraction(t)
        ops.append([tok[0], tuple(qs), bit, cond, ang])
    return header, ops


def op_text(op):
    name, qs, bit, cond, ang = op
    s = name + ''.join(' q%d' % q for q in qs)
    if bit is not None:
        s += ' b%d' % bit
    if ang is not None:
        s += ' ' + str(ang_dec(ang))
    if cond is not None:
        s += ' if b%d' % cond
    return s


def ang_dec(a):
    # exact decimal of a dyadic fraction
    n, d = a.as_integer_ratio()
    k = d.bit_length() - 1
    assert d == 1 << k, a
    if k == 0:
        return str(n)
    v = n * 5 ** k
    s = str(v).rjust(k + 1, '0')
    s = s[:-k] + '.' + s[-k:]
    s = s.rstrip('0').rstrip('.')
    return s


def write_kmx(path, header, ops):
    with open(path, 'w') as f:
        for h in header:
            f.write(h + '\n')
        for op in ops:
            f.write(op_text(op) + '\n')


def x_lanes():
    x = np.arange(1, NX + 1, dtype=np.int64)
    x = np.concatenate([x, np.ones(W * 64 - NX, dtype=np.int64)])
    out = np.zeros((22, W), dtype=np.uint64)
    for j in range(22):
        out[j] = np.packbits(((x >> j) & 1).astype(np.uint8), bitorder='little').view(np.uint64)
    return out


def popcount(v):
    return int(np.unpackbits((v & PADMASK).view(np.uint8)).sum())


def unpack(v):
    return np.unpackbits(v.view(np.uint8), bitorder='little')[:NX]


TOF = ('CCX', 'CCZ', 'CSWAP')


class Sim:
    def __init__(self, nq, mode='zero', seed=1):
        self.nq = nq
        self.S = np.zeros((nq, W), np.uint64)
        self.S[:22] = x_lanes()
        self.P = np.zeros(W, np.uint64)
        self.rot = np.zeros(NX, np.uint64)
        self.bits = {}
        self.stack = [PADMASK.copy()]
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.tof = 0
        self.nrot = 0

    def outcome(self):
        if self.mode == 'zero':
            return np.zeros(W, np.uint64)
        if self.mode == 'one':
            return PADMASK.copy()
        return self.rng.integers(0, 2 ** 64, W, dtype=np.uint64, endpoint=False)

    def bit(self, b):
        v = self.bits.get(b)
        if v is None:
            v = np.zeros(W, np.uint64)
            self.bits[b] = v
        return v

    def mask(self, op):
        m = self.stack[-1]
        if op[3] is not None and op[0] != 'PUSH_CONDITION':
            m = m & self.bit(op[3])
        return m

    def step(self, op):
        S = self.S
        name, qs = op[0], op[1]
        if name == 'PUSH_CONDITION':
            self.stack.append(self.stack[-1] & self.bit(op[3]))
            return
        if name == 'POP_CONDITION':
            self.stack.pop()
            return
        m = self.mask(op)
        if name == 'CX':
            S[qs[1]] ^= S[qs[0]] & m
        elif name == 'X':
            S[qs[0]] ^= m
        elif name == 'CCX':
            S[qs[2]] ^= S[qs[0]] & S[qs[1]] & m
            self.tof += popcount(m)
        elif name == 'CZ':
            self.P ^= S[qs[0]] & S[qs[1]] & m
        elif name == 'Z':
            self.P ^= S[qs[0]] & m
        elif name == 'CCZ':
            self.P ^= S[qs[0]] & S[qs[1]] & S[qs[2]] & m
            self.tof += popcount(m)
        elif name == 'CSWAP':
            d = S[qs[0]] & (S[qs[1]] ^ S[qs[2]]) & m
            S[qs[1]] ^= d
            S[qs[2]] ^= d
            self.tof += popcount(m)
        elif name == 'SWAP':
            d = (S[qs[0]] ^ S[qs[1]]) & m
            S[qs[0]] ^= d
            S[qs[1]] ^= d
        elif name == 'HMR':
            r = self.outcome() & m
            b = self.bit(op[2])
            self.bits[op[2]] = (b & ~m) | r
            self.P ^= S[qs[0]] & r
            S[qs[0]] &= ~m
        elif name == 'R':
            S[qs[0]] &= ~m
        elif name == 'NEG':
            self.P ^= m
        elif name == 'BIT_INVERT':
            self.bits[op[2]] = self.bit(op[2]) ^ m
        elif name == 'BIT_STORE0':
            self.bits[op[2]] = self.bit(op[2]) & ~m
        elif name == 'BIT_STORE1':
            self.bits[op[2]] = self.bit(op[2]) | m
        elif name == 'Z_POW':
            u = np.uint64(half_turns_to_units(op[4]))
            self.rot += unpack(S[qs[0]] & m).astype(np.uint64) * u
            self.nrot += 1
        else:
            raise ValueError(name)

    def run(self, ops, lo=0, hi=None, hook=None):
        hi = len(ops) if hi is None else hi
        for i in range(lo, hi):
            if hook is not None:
                hook(i, self)
            self.step(ops[i])

    def phase(self):
        return self.rot + unpack(self.P).astype(np.uint64) * np.uint64(1 << 63)

    def final_ok(self):
        xl = x_lanes()
        xok = all(np.array_equal(self.S[j] & PADMASK, xl[j] & PADMASK) for j in range(22))
        dirty = [w for w in range(22, self.nq) if (self.S[w] & PADMASK).any()]
        return xok, dirty


def nqubits(header, ops):
    return 1 + max(q for op in ops for q in op[1])


def base_phase(path_or_ops, cache=None):
    if isinstance(path_or_ops, str):
        h, ops = parse(path_or_ops)
    else:
        ops = path_or_ops
    s = Sim(max(39, nqubits(None, ops)), "zero")
    s.run(ops)
    xok, dirty = s.final_ok()
    assert xok and not dirty
    return s.phase()


def check_ops(ops, ph0, modes=(('zero', 0), ('one', 0), ('rand', 1), ('rand', 2), ('rand', 3)), verbose=True):
    allok = True
    tofs = []
    nq = max(39, nqubits(None, ops))
    for mode, seed in modes:
        t0 = time.time()
        s = Sim(nq, mode, seed)
        s.run(ops)
        xok, dirty = s.final_ok()
        bad = int(np.count_nonzero(s.phase() != ph0))
        ok = xok and not dirty and bad == 0
        allok &= ok
        if mode == 'rand':
            tofs.append(s.tof / NX)
        if verbose:
            print('  %s%s: x restored %s, dirty %s, phase differs on %d inputs, tof/shot %.4f [%.1fs]' % (
                mode, seed if mode == 'rand' else '', xok, dirty, bad, s.tof / NX, time.time() - t0), flush=True)
        if not ok:
            break
    return allok, (sum(tofs) / len(tofs) if tofs else None)


def expected_tof(ops):
    """Exact expectation of executed Toffoli-like gates per shot, ASSUMING each condition bit is an independent
    fair coin per block level (true when conditions are HMR outcomes or invert of them)."""
    lvl = 0
    tot = Fraction(0)
    for op in ops:
        if op[0] == 'PUSH_CONDITION':
            lvl += 1
        elif op[0] == 'POP_CONDITION':
            lvl -= 1
        elif op[0] in TOF:
            tot += Fraction(1, 2 ** (lvl + (1 if op[3] is not None else 0)))
    return tot


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        hb, ob = parse(sys.argv[2])
        hn, on = parse(sys.argv[3])
        t0 = time.time()
        ph0 = base_phase(ob)
        print('base phase computed [%.1fs]; base static exp tof %s; new %s' % (
            time.time() - t0, float(expected_tof(ob)), float(expected_tof(on))))
        ok, tof = check_ops(on, ph0)
        print('CHECK %s  mean tof/shot (rand) %s' % ('PASS' if ok else 'FAIL', tof))
