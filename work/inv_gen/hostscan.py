"""F3-host scan: for each wire, ops where it is READ (control / phase / swap / measure / reset) and whether its value on the
special lanes x<64 (k>=8) is constant (all 63 lanes, all 3 outcome modes). Saves hostscan.npz (read[i,q], const[i,q], val[i,q])."""
import sys, numpy as np, sim
path, out = sys.argv[1], sys.argv[2]
h, ops = sim.parse(path); nq = sim.nqubits(h, ops); n = len(ops)
read = np.zeros((n, nq), bool)
for i, op in enumerate(ops):
    nm, qs = op[0], op[1]
    if nm in ('CX',): read[i, qs[0]] = True
    elif nm in ('CCX',): read[i, qs[0]] = read[i, qs[1]] = True
    elif nm in ('CZ', 'Z', 'CCZ', 'CSWAP', 'SWAP', 'HMR', 'R', 'Z_POW'):
        for q in qs: read[i, q] = True
SM = np.uint64((1 << 63) - 1)  # lanes 0..62 = x 1..63
const = np.ones((n, nq), bool); val = np.full((n, nq), -1, np.int8)
for mode, seed in (('zero', 0), ('one', 0), ('rand', 1)):
    s = sim.Sim(nq, mode, seed)
    for i, op in enumerate(ops):
        s.step(op)
        w0 = s.S[:, 0] & SM
        c0 = (w0 == 0); c1 = (w0 == SM)
        v = np.where(c0, 0, np.where(c1, 1, -1)).astype(np.int8)
        ok = (v >= 0) & ((val[i] == -1) | (val[i] == v)) if mode == 'zero' else (v >= 0) & (val[i] == v)
        const[i] &= ok
        if mode == 'zero': val[i] = v
    print(mode, 'done', flush=True)
np.savez_compressed(out, read=read, const=const, val=val)
