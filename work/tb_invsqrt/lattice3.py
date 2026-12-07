import itertools
import pickle

import numpy as np

import sim

h, ops = sim.parse('b1.kmx')
rng = np.random.default_rng(3)
big = np.concatenate([np.arange(63, 20000), rng.choice(np.arange(20000, sim.NX), 3000, replace=False)])
wb = big >> 6
shb = (big & 63).astype(np.uint64)


def bigint(v):
    return int.from_bytes(np.packbits(((v[wb] >> shb) & np.uint64(1)).astype(np.uint8), bitorder='little').tobytes(),
                          'little')


def small(v):
    return tuple(int((v[k >> 6] >> np.uint64(k & 63)) & np.uint64(1)) for k in range(63))


ONESB = (1 << len(big)) - 1
s = sim.Sim(39, 'rand', 1)
lvl = 0
prev = True
gens = {}
for i, op in enumerate(ops):
    if lvl == 0 and prev and not (9396 <= i <= 9410):
        vecs = [bigint(s.S[q]) for q in range(39)] + [ONESB]
        basis = []
        null = []
        for k, v in enumerate(vecs):
            c = 1 << k
            for p, bv, bc in basis:
                if (v >> p) & 1:
                    v ^= bv
                    c ^= bc
            if v:
                basis.append((v.bit_length() - 1, v, c))
            else:
                null.append(c)
        if 0 < len(null) <= (16 if 9250 <= i <= 9420 else 10):
            sm = [small(s.S[q]) for q in range(39)] + [tuple([1] * 63)]
            for bits in itertools.product([0, 1], repeat=len(null)):
                if not any(bits):
                    continue
                c = 0
                for b, nv in zip(bits, null):
                    if b:
                        c ^= nv
                f = [0] * 63
                for k in range(40):
                    if (c >> k) & 1:
                        f = [a ^ b for a, b in zip(f, sm[k])]
                f = tuple(f)
                if any(f) and f not in gens:
                    gens[f] = (i, [k for k in range(40) if (c >> k) & 1])
    nm = op[0]
    if nm == 'PUSH_CONDITION':
        lvl += 1
    elif nm == 'POP_CONDITION':
        lvl -= 1
    s.step(op)
    prev = not (nm in ('CX', 'X', 'SWAP', 'Z', 'CZ', 'Z_POW', 'NEG', 'CCZ', 'BIT_INVERT') and op[3] is None and lvl == 0)
pickle.dump(gens, open('gens63b.pkl', 'wb'))
print('generators', len(gens))
