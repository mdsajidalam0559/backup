#!/usr/bin/env python3
"""snap.py -- record sampled-lane wire values after every op (change log), for span analysis.

Lanes: NS lanes of x drawn from [1, NX] (fixed seed, includes small x), simulated in 'rand' mode
(per-lane random measurement outcomes) and additionally the same lanes in 'zero' and 'one' modes are
concatenated, so a relation found holds across modes on the sample.

Output snap.npz: init (nq, NB) uint8 packed, wid (nops,3) int16 (-1 = none), val (nops,3,NB) uint8
usage: snap.py CIRCUIT.kmx OUT.npz [NS]
"""
import sys
import numpy as np
import sim


def lanes(ns, seed=11):
    rng = np.random.default_rng(seed)
    a = np.arange(1, 600)
    b = rng.choice(np.arange(600, sim.NX + 1), ns - len(a), replace=False)
    return np.sort(np.concatenate([a, b]))  # x values


def main():
    path, outp = sys.argv[1], sys.argv[2]
    ns = int(sys.argv[3]) if len(sys.argv) > 3 else 3072
    h, ops = sim.parse(path)
    nq = sim.nqubits(h, ops)
    xs = lanes(ns) - 1
    w, sh = xs >> 6, (xs & 63).astype(np.uint64)
    sims = [sim.Sim(nq, 'rand', 5), sim.Sim(nq, 'zero'), sim.Sim(nq, 'one')]

    def grab(q):
        return np.packbits(np.concatenate([((s.S[q][w] >> sh) & np.uint64(1)).astype(np.uint8) for s in sims]),
                           bitorder='little')

    NB = (3 * ns + 7) // 8
    init = np.stack([grab(q) for q in range(nq)])
    wid = -np.ones((len(ops), 3), np.int16)
    val = np.zeros((len(ops), 3, NB), np.uint8)
    for i, op in enumerate(ops):
        for s in sims:
            s.step(op)
        for j, q in enumerate(op[1][:3]):
            wid[i, j] = q
            val[i, j] = grab(q)
        if i % 10000 == 0:
            print(i, flush=True)
    np.savez_compressed(outp, init=init, wid=wid, val=val, xs=xs + 1)


if __name__ == '__main__':
    main()
