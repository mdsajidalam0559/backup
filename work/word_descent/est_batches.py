"""Per-batch estimate of the even-step live-word lever at the v24 point (fixed weights, closed form):
sum over words of the best negative single move (independent, upper-ish) and the exact gain of the top 12 moves."""
import sys, time, numpy as np
from score import Scorer, eval_batch, allowed
S = Scorer(sys.argv[1]); steps = [-8, -4, -2, 2, 4, 8]
L0 = S.L0; w0 = S.words.copy()
for k in [int(x) for x in sys.argv[2].split(',')]:
    t = time.time(); A = []; R = []; meta = []
    for a in range(1219):
        for s in range(5 * k, 5 * k + 5):
            if not S.live[a, s]: continue
            wo = S.words[a, s]
            for d in steps:
                wn = (wo + d) % 128
                if not allowed(wo, wn): continue
                row = S.words[a].copy(); row[s] = wn; A.append(a); R.append(row); meta.append((a, s, d))
    dL = eval_batch(S, np.array(A), np.array(R))
    best = {}
    for (a, s, d), v in zip(meta, dL):
        if v < best.get((a, s), 0): best[(a, s)] = v
    sneg = sum(best.values())
    order = np.argsort(dL); used = set(); acc = []
    for i in order:
        if dL[i] >= 0 or len(acc) >= 12: break
        if meta[i][0] in used: continue
        used.add(meta[i][0]); acc.append(i)
    nw = w0.copy()
    for i in acc:
        a, s, d = meta[i]; nw[a, s] = (nw[a, s] + d) % 128
    S.apply(nw); act12 = S.L0 - L0; S.apply(w0)
    print(f'batch {k}: words with a negative move {len(best)}  independent sum {sneg:.3e}  top-12 pred {dL[acc].sum():.3e} actual {act12:.3e}  {time.time()-t:.0f}s', flush=True)
