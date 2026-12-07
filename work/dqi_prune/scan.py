"""Scan per-k strata: Toffolis that never fire, HMRs whose measured value is (near) constant. Weighted by P(k)."""
import numpy as np, sys, os
wp = np.fromfile('sim/wp.bin', dtype=np.float64)
ks = [k for k in range(18, 36) if os.path.exists(f'runs/strata/t{k}.out')]
P = np.array([wp[k] for k in ks]); Ptot = P.sum()
def rd_t(fn):
    d = np.fromfile(fn, dtype=np.int64); nt = d[0]
    ex = d[1:1 + nt].view(np.uint64).astype(np.float64); fi = d[1 + nt:1 + 2 * nt].view(np.uint64).astype(np.float64)
    op = d[1 + 2 * nt:1 + 3 * nt]; ns = d[1 + 3 * nt]; return ex, fi, op, ns
def rd_h(fn):
    d = np.fromfile(fn, dtype=np.int64); n = d[0]
    return d[1:1 + n], d[1 + n:1 + 2 * n].astype(np.float64), d[1 + 2 * n:1 + 3 * n].astype(np.float64)
EX = []; FI = []; HO = []; HA = []
for k in ks:
    ex, fi, op, ns = rd_t(f'runs/strata/t{k}.out'); EX.append(ex / ns); FI.append(fi)
    hop, ho, ha = rd_h(f'runs/strata/h{k}.bin'); HO.append(ho); HA.append(ha)
EX = np.array(EX); FI = np.array(FI); HO = np.array(HO); HA = np.array(HA)
exw = (P[:, None] * EX).sum(0) / Ptot          # executed per shot (P(k)-weighted over k>=18)
nofire = FI.sum(0) == 0
print('strata', ks, 'shots/stratum', ns)
print('Toffolis', len(op), 'executed/shot', exw.sum())
print('never fire on any stratum:', nofire.sum(), 'executed/shot of those:', exw[nofire].sum())
# fire only on some k
firek = FI > 0
only_rare = (~firek[[i for i, k in enumerate(ks) if k >= 23]].any(0)) & firek.any(0)
print('fire only for k<=22:', only_rare.sum(), 'exec/shot', exw[only_rare].sum())
order = np.argsort(-exw * nofire)
print('top never-firing gates (op, exec/shot):')
for j in order[:40]:
    if not nofire[j] or exw[j] < 1e-3: break
    print(' ', op[j], f'{exw[j]:.4f}')
np.save('runs/strata_nofire.npy', np.stack([op[nofire], exw[nofire]]))
# HMR value stats
onefrac = HO / np.maximum(HA, 1)
act = HA.sum(0) > 0
c0 = act & (HO.sum(0) == 0); c1 = act & (HO.sum(0) == HA.sum(0))
print('HMRs', len(hop), 'active', act.sum(), 'always 0:', c0.sum(), 'always 1:', c1.sum())
np.save('runs/strata_hmr.npy', np.stack([hop, HO.sum(0), HA.sum(0)]))
for fl in sys.argv[1:]:
    o = int(fl); i = np.searchsorted(hop, o)
    print('HMR', o, 'one-rate by k:', ' '.join(f'{k}:{onefrac[j, i]:.3g}' for j, k in enumerate(ks)))
