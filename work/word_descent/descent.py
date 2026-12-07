"""Greedy closed-form word descent at fixed weights (estimate of the lambda gain from live-word moves).
usage: descent.py SRC_NPZ OUT_PREFIX BATCHES(comma) STEPS(comma) [K] [maxrounds] [addr_filter]"""
import sys, time, json, numpy as np
from score import Scorer, eval_batch, allowed
src, outp = sys.argv[1], sys.argv[2]
batches = [int(x) for x in sys.argv[3].split(',')]
steps = [int(x) for x in sys.argv[4].split(',')]
K = int(sys.argv[5]) if len(sys.argv) > 5 else 60
maxr = int(sys.argv[6]) if len(sys.argv) > 6 else 40
filt = sys.argv[7] if len(sys.argv) > 7 else None   # e.g. "low=7" : only addresses with that low column
S = Scorer(src)
w0 = S.words.copy()
log = open(outp + '.log', 'a')
def P(s):
    print(s, flush=True); log.write(s + '\n'); log.flush()
P(f'src {src} batches {batches} steps {steps} K {K} filt {filt} base {S.base} y {S.y} L0 {S.L0:.12f}')
slots = [5 * k + s for k in batches for s in range(5)]
addr_ok = np.ones(1219, bool)
if filt:
    for f in filt.split(';'):
        key, val = f.split('=')
        vals = [int(v) for v in val.split('/')]
        if key == 'low':
            addr_ok = addr_ok & np.isin(np.arange(1219) % 16, vals)
L_start = S.L0; leff_start = S.parts0[0]
hist = []
for rnd in range(maxr):
    t = time.time()
    A = []; Rw = []; meta = []
    for a in range(1219):
        if not addr_ok[a]:
            continue
        for s in slots:
            if not S.live[a, s]:
                continue
            wo = S.words[a, s]
            for d in steps:
                wn = (wo + d) % 128
                if not allowed(wo, wn):
                    continue
                row = S.words[a].copy(); row[s] = wn
                A.append(a); Rw.append(row); meta.append((a, s, d))
    A = np.array(A); Rw = np.array(Rw)
    dL = eval_batch(S, A, Rw)
    order = np.argsort(dL)
    used = set(); acc = []
    for i in order:
        if dL[i] >= -1e-9:
            break
        a = meta[i][0]
        if a in used:
            continue
        used.add(a); acc.append(i)
        if len(acc) >= K:
            break
    nneg = int((dL < -1e-9).sum())
    if not acc:
        P(f'round {rnd}: no improving move ({len(A)} cands)'); break
    L_before = S.L0; wprev = S.words.copy()
    while True:
        pred = dL[acc].sum()
        neww = wprev.copy()
        for i in acc:
            a, s, d = meta[i]; neww[a, s] = (neww[a, s] + d) % 128
        S.apply(neww)
        act = S.L0 - L_before
        if act <= 0.5 * pred or len(acc) == 1:
            break
        acc = acc[:max(1, len(acc) // 2)]
    if act >= 0:
        S.apply(wprev); P(f'round {rnd}: no actual gain'); break
    hist.append((rnd, len(acc), pred, act))
    nch = int((S.words != w0).sum())
    P(f'round {rnd}: cands {len(A)} neg {nneg} acc {len(acc)} pred {pred:.3e} actual {act:.3e} L {S.L0:.9f} '
      f'(total {S.L0 - L_start:.6e}) leff@fixedW {S.parts0[0]:.9f} changed words {nch} {time.time() - t:.0f}s')
    np.save(outp + '_words.npy', S.words)
d = S.words != w0
P(f'FINAL dL {S.L0 - L_start:.6e} words changed {int(d.sum())} steps ' +
  json.dumps({int(k): int(v) for k, v in zip(*np.unique(((S.words - w0 + 64) % 128 - 64)[d], return_counts=True))}))
