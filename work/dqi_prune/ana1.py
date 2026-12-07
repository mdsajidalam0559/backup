import numpy as np, sys
# probe layout: probe0 = 25 qubits (837 + 24 W) at 60139934; probe1 q78@60140003; probe2 q78@60140004
fn, W = sys.argv[1], int(sys.argv[2]); meta = sys.argv[3] if len(sys.argv) > 3 else None
nq = [25, 1, 1]; PB = sum(nq) * W
d = np.fromfile(fn, dtype=np.uint64)
nb = len(d) // PB; d = d[:nb * PB].reshape(nb, sum(nq), W)
def bits(x):  # (nb, W) uint64 -> (nb*W*64,) bool
    return np.unpackbits(x.view(np.uint8).reshape(nb, W * 8), axis=1, bitorder='little').reshape(-1).astype(bool)
v837 = bits(d[:, 0]); Wz = bits(d[:, 1])  # q4 probed after X q4 (already negated)
for i in range(2, 25): Wz &= ~bits(d[:, i])
v78 = bits(d[:, 26]); pre = bits(d[:, 25])
print('shots', len(v837), 'v837', v837.sum(), 'W=0', Wz.sum(), 'v837&W=0', (v837 & Wz).sum(), 'q78 after', v78.sum(), 'q78 pre', pre.sum())
if meta:
    S = W * 64; mb = S * (1 + 140)
    m = np.fromfile(meta, dtype=np.uint8)[:nb * mb].reshape(nb, mb)
    k = m[:, :S].reshape(-1)
    for kk in np.unique(k):
        s = k == kk
        print(f'k={kk}: n={s.sum()} v837={v837[s].sum()} W0={Wz[s].sum()} v78={v78[s].sum()}')
