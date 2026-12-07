"""Per-stage static op counts (HMR, CCZ, CCX, CSWAP, conditioned Toffolis) + executed Toffolis by type, base.kmb."""
import sys, numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/tb_dqi')
import kmb
from ex import load
k = kmb.read('base.kmb')
o = np.asarray(k.ops); base = o & 0x7F; cond = (o & 0x80) != 0
e, f, op, ns = load()
tb = base[op]   # type of each toffoli op
R = [l.split() for l in open('runs/stage_ranges.txt') if len(l.split()) == 4]
R = [(int(a), int(b), n.split('/')[-1]) for a, b, _, n in R]
# merge field sites into neighbours for readability
print(f"{'stage':40s} {'HMR':>7s} {'CCXst':>7s} {'CCZst':>7s} {'CSWst':>6s} | {'exCCX':>8s} {'exCCZ':>8s} {'exCSW':>7s} {'exTOT':>8s}")
for s, t, n in R:
    if t == s: continue
    sl = slice(s, t)
    h = int((base[sl] == 0x50).sum())
    cx = int((base[sl] == 0x31).sum()); cz = int((base[sl] == 0x30).sum()); cs = int((base[sl] == 0x32).sum())
    m = (op >= s) & (op < t)
    ex = [e[m & (tb == c)].sum() for c in (0x31, 0x30, 0x32)]
    if h + cx + cz + cs == 0: continue
    print(f'{n:40s} {h:7d} {cx:7d} {cz:7d} {cs:6d} | {ex[0]:8.0f} {ex[1]:8.0f} {ex[2]:7.0f} {sum(ex):8.0f}')
