"""Busy width restricted to k classes (k=0: x>=2^20; k>=1) over 3 modes; reports max width per class per window."""
import sys, numpy as np, sim
path = sys.argv[1]; step = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
h, ops = sim.parse(path); nq = sim.nqubits(h, ops)
x = np.arange(1, sim.NX + 1)
def mask(sel):
    b = np.zeros(sim.W * 64, np.uint8); b[:sim.NX] = sel
    return np.packbits(b, bitorder='little').view(np.uint64)
M = {'k0': mask(x >= 1 << 20), 'k>=1': mask(x < 1 << 20)}
res = {c: np.zeros(len(ops), np.int64) for c in M}
for mode, seed in (('zero', 0), ('one', 0), ('rand', 1)):
    s = sim.Sim(nq, mode, seed); busy = {c: 0 for c in M}
    for i, op in enumerate(ops):
        s.step(op)
        for c, m in M.items():
            for q in op[1]:
                if (s.S[q] & m).any(): busy[c] |= 1 << q
                else: busy[c] &= ~(1 << q)
            res[c][i] = max(res[c][i], bin(busy[c]).count('1'))
np.savez("kwidth_res.npz", **{c.replace(">=","ge"): res[c] for c in M})
for c in M:
    r = res[c]; print(c, 'max', r.max(), 'ops at max', int((r == r.max()).sum()))
for a in range(0, len(ops), step):
    print(f'{a:6d}', ' '.join(f'{c}:{res[c][a:a+step].max():2d}' for c in M))
