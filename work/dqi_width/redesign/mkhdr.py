"""mkhdr.py C.kmb OUT.bin [W]: wsim/psim GEN-mode header (nb=0, W, niq, nib, qids S0..S69 bits LE, bids E0..E4094)."""
import sys, numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/tb_dqi'); import kmb
k = kmb.read(sys.argv[1]); W = int(sys.argv[3]) if len(sys.argv) > 3 else 32
reg = {n: ids for n, ids, isq in k.registers}
q = np.concatenate([reg[f'S{i}'] for i in range(70)]).astype(np.int32)
b = np.concatenate([reg[f'E{j}'] for j in range(4095)]).astype(np.int32)
with open(sys.argv[2], 'wb') as f:
    np.array([0, W, len(q), len(b)], np.int32).tofile(f); q.tofile(f); b.tofile(f)
print(len(q), len(b))
