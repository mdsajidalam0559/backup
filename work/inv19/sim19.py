#!/usr/bin/env python3
"""sim75.py -- bit-sliced simulator for the 37-qubit invsqrt kmx on a chosen set of inputs x.

Lanes = inputs.  HMR outcomes per lane (modes zero / one / rand seed).  Phase: Z-type XOR bit P plus
uint64 rotation units (2^-64 turn) per lane, as the official verifier rounds them.
Per-op executed counts (fires[i] = number of lanes where op i executed) for cost analysis.

Light by design: use a sample of x (e.g. 2^16) locally; all-x runs go to Kaggle.
"""
import sys
import time
from fractions import Fraction

import numpy as np

MAXX = 3133452
MASK64 = (1 << 64) - 1
TOF = ('CCX', 'CCZ', 'CSWAP')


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


def ang_dec(a):
    n, d = a.as_integer_ratio()
    k = d.bit_length() - 1
    assert d == 1 << k, a
    if k == 0:
        return str(n)
    sgn = '-' if n < 0 else ''
    v = abs(n) * 5 ** k
    s = str(v).rjust(k + 1, '0')
    s = s[:-k] + '.' + s[-k:]
    s = s.rstrip('0').rstrip('.')
    return sgn + s


def op_text(op):
    name, qs, bit, cond, ang = op
    s = name + ''.join(' q%d' % q for q in qs)
    if bit is not None:
        s += ' b%d' % bit
    if ang is not None:
        s += ' ' + ang_dec(ang)
    if cond is not None:
        s += ' if b%d' % cond
    return s


def write_kmx(path, header, ops):
    with open(path, 'w') as f:
        for h in header:
            f.write(h + '\n')
        for op in ops:
            f.write(op_text(op) + '\n')


class Sim:
    def __init__(self, xs, nq=36, mode='zero', seed=1, count=True):
        self.xs = np.asarray(xs, dtype=np.int64)
        self.N = len(self.xs)
        self.W = (self.N + 63) // 64
        W = self.W
        self.pad = np.full(W, np.uint64(MASK64), np.uint64)
        r = self.N - 64 * (W - 1)
        if r < 64:
            self.pad[-1] = np.uint64((1 << r) - 1)
        self.nq = nq
        self.S = np.zeros((nq, W), np.uint64)
        xp = np.concatenate([self.xs, np.zeros(W * 64 - self.N, np.int64)])
        for j in range(22):
            self.S[j] = np.packbits(((xp >> j) & 1).astype(np.uint8), bitorder='little').view(np.uint64)
        self.x0 = self.S[:22].copy()
        self.P = np.zeros(W, np.uint64)
        self.rot = np.zeros(self.N, np.uint64)
        self.bits = {}
        self.stack = [self.pad.copy()]
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.count = count
        self.fires = None
        self.tof = 0

    def unpack(self, v):
        return np.unpackbits(v.view(np.uint8), bitorder='little')[:self.N]

    def pc(self, v):
        return int(np.unpackbits((v & self.pad).view(np.uint8)).sum())

    def outcome(self):
        if self.mode == 'zero':
            return np.zeros(self.W, np.uint64)
        if self.mode == 'one':
            return self.pad.copy()
        return self.rng.integers(0, 2 ** 64, self.W, dtype=np.uint64, endpoint=False)

    def bit(self, b):
        v = self.bits.get(b)
        if v is None:
            v = np.zeros(self.W, np.uint64)
            self.bits[b] = v
        return v

    def step(self, i, op):
        S = self.S
        name, qs = op[0], op[1]
        if name == 'PUSH_CONDITION':
            self.stack.append(self.stack[-1] & self.bit(op[3]))
            return
        if name == 'POP_CONDITION':
            self.stack.pop()
            return
        m = self.stack[-1]
        if op[3] is not None:
            m = m & self.bit(op[3])
        if self.fires is not None:
            self.fires[i] = self.pc(m)
        if name == 'CX':
            S[qs[1]] ^= S[qs[0]] & m
        elif name == 'X':
            S[qs[0]] ^= m
        elif name == 'CCX':
            S[qs[2]] ^= S[qs[0]] & S[qs[1]] & m
        elif name == 'CZ':
            self.P ^= S[qs[0]] & S[qs[1]] & m
        elif name == 'Z':
            self.P ^= S[qs[0]] & m
        elif name == 'CCZ':
            self.P ^= S[qs[0]] & S[qs[1]] & S[qs[2]] & m
        elif name == 'CSWAP':
            d = S[qs[0]] & (S[qs[1]] ^ S[qs[2]]) & m
            S[qs[1]] ^= d
            S[qs[2]] ^= d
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
            self.rot += self.unpack(S[qs[0]] & m).astype(np.uint64) * u
        else:
            raise ValueError(name)

    def run(self, ops, lo=0, hi=None, hook=None, count=False):
        hi = len(ops) if hi is None else hi
        if count and self.fires is None:
            self.fires = np.zeros(len(ops), np.int64)
        for i in range(lo, hi):
            if hook is not None:
                hook(i, self)
            self.step(i, ops[i])
        return self

    def phase(self):
        return self.rot + self.unpack(self.P).astype(np.uint64) * np.uint64(1 << 63)

    def final_ok(self):
        xok = all(np.array_equal(self.S[j] & self.pad, self.x0[j] & self.pad) for j in range(22))
        dirty = [w for w in range(22, self.nq) if (self.S[w] & self.pad).any()]
        return xok, dirty


def reference(xs):
    """target and tol (uint64 units) exactly as the verifier."""
    import math
    rs = [math.isqrt((1 << 130) // int(x)) for x in xs]
    target = np.array([((r + 1) >> 1) & MASK64 for r in rs], dtype=np.uint64)
    tol = np.array([min(r >> 25, 1 << 63) for r in rs], dtype=np.uint64)
    return target, tol


def margins(xs, ph):
    tg, tol = reference(xs)
    e = (ph - tg).view(np.int64)
    return tol.astype(np.int64) - np.abs(e), e


def sample_x(n, seed=0, extra=()):
    rng = np.random.default_rng(seed)
    xs = np.unique(np.concatenate([rng.integers(1, MAXX + 1, n), np.arange(1, 2049), [MAXX], np.array(extra, np.int64)]))
    return xs


def check(ops, xs, ph0, modes=(('zero', 0), ('one', 0), ('rand', 1), ('rand', 2)), nq=36, verbose=True):
    """x restored, scratch clean, phase == ph0 on every lane for each mode; returns (ok, mean tof/shot over rand)."""
    tofs, ok = [], True
    for mode, seed in modes:
        s = Sim(xs, nq, mode, seed).run(ops, count=True)
        xok, dirty = s.final_ok()
        bad = int(np.count_nonzero(s.phase() != ph0)) if ph0 is not None else 0
        tof = sum(int(s.fires[i]) for i, op in enumerate(ops) if op[0] in TOF) / s.N
        if mode == 'rand':
            tofs.append(tof)
        good = xok and not dirty and bad == 0
        if verbose:
            print('  %s%s: x %s dirty %s phase-bad %d tof/shot %.4f' % (mode, seed if mode == 'rand' else '', xok,
                                                                         dirty, bad, tof), flush=True)
        ok &= good
        if not good:
            break
    return ok, (sum(tofs) / len(tofs) if tofs else None)


if __name__ == '__main__':
    h, ops = parse(sys.argv[1])
    xs = sample_x(int(sys.argv[2]) if len(sys.argv) > 2 else 1 << 14)
    t0 = time.time()
    s = Sim(xs, 36, 'rand', 1).run(ops, count=True)
    xok, dirty = s.final_ok()
    m, e = margins(xs, s.phase())
    tof = sum(int(s.fires[i]) for i, op in enumerate(ops) if op[0] in TOF) / s.N
    print('N', s.N, 'x ok', xok, 'dirty', dirty, 'min margin', int(m.min()), 'worst ratio',
          float((np.abs(e) / (m + np.abs(e))).max()), 'tof/shot', tof, '%.1fs' % (time.time() - t0))
