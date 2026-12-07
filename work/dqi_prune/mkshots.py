"""mkshots.py: write a psim input file (W=32, 2048 shots/batch) from explicit error patterns.
patterns: list of (pos list, val list); mbuc random (seeded). Usage as module: write(path, patterns, seed)."""
import numpy as np, sys
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/tb_dqi')
AL = np.fromfile('/home/sajid/Work/google_quantum_ai/work/dqi_prune/sim/antilog.bin', dtype=np.int32).astype(np.int64)
LG = np.zeros(4096, np.int64); LG[AL] = np.arange(4095)
HDR = '/home/sajid/Work/google_quantum_ai/work/dqi_prune/runs/hdr32.bin'
def write(path, patterns, seed=1, W=32):
    S = W * 64; h = open(HDR, 'rb').read()
    nb = (len(patterns) + S - 1) // S
    hdr = np.frombuffer(h[:16], np.int32).copy(); hdr[0] = nb; hdr[1] = W
    rng = np.random.default_rng(seed); rows = np.arange(1, 71)[:, None]
    with open(path, 'wb') as f:
        f.write(hdr.tobytes()); f.write(h[16:])
        for b in range(nb):
            pats = patterns[b * S:(b + 1) * S]; pats = pats + [pats[-1]] * (S - len(pats))
            mbuc = rng.integers(0, 4096, size=(S, 4095)); syn = np.zeros((S, 70), np.int64); ph = np.zeros(S, bool)
            for s, (pos, val) in enumerate(pats):
                pos = np.asarray(pos, np.int64); val = np.asarray(val, np.int64)
                if len(pos):
                    syn[s] = np.bitwise_xor.reduce(AL[(LG[val][None, :] + rows * pos[None, :]) % 4095], axis=1)
                    ph[s] = sum(int(x).bit_count() for x in val & mbuc[s, pos]) & 1
            out = []
            for vals, nreg in ((syn, 70), (mbuc, 4095)):
                packed = np.empty((nreg, 12, S // 8), np.uint8)
                for kk in range(12): packed[:, kk, :] = np.packbits(((vals >> kk) & 1).astype(np.uint8).T, axis=1, bitorder='little')
                out.append(packed.tobytes())
            out.append(np.packbits(ph.astype(np.uint8), bitorder='little').tobytes())
            f.write(b''.join(out))
    return nb
