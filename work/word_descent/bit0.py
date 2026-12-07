"""Free bit-0 moves: for batch k in {2,3,8,9,12,13,14}, flip bit 0 of slot s at addresses (h,l) with f(h)^g(l)=1,
f in span(bank features of loaders k, k+1) (two parity constraints), g any low function.  Zero Toffoli change
(only the linear rest of loaders k and k+1).  Estimate with exact single-flip dL at fixed weights; optimise per slot
(enumerate g over 2^16, best f per bank, then fix parities); then apply and verify exactly; iterate.
usage: bit0.py SRC OUTPREFIX BATCHES [rounds]"""
import sys, time, json, numpy as np
from score import Scorer, eval_batch
src, outp = sys.argv[1], sys.argv[2]
batches = [int(x) for x in sys.argv[3].split(',')]
rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 3
BIT = int(sys.argv[5]) if len(sys.argv) > 5 else 0
FL = (1 << BIT) | (64 if BIT == 5 else 0)
CHK = np.load('/home/sajid/Work/google_quantum_ai/work/word_descent/checks.npz')
S = Scorer(src)
w0 = S.words.copy()
A_ = np.arange(1219); BANK, LOW = A_ >> 4, A_ & 15
log = open(outp + '.log', 'a')
def P(s):
    print(s, flush=True); log.write(s + '\n'); log.flush()
P(f'src {src} batches {batches} base {S.base} L0 {S.L0:.12f}')
G = np.array([[(g >> l) & 1 for l in range(16)] for g in range(1 << 16)], np.float64)   # 65536 x 16


def flip_costs(slots):
    A = []; R = []; meta = []
    for s in slots:
        for a in range(1219):
            if not S.live[a, s]:
                continue
            wo = S.words[a, s]; wn = wo ^ FL
            row = S.words[a].copy(); row[s] = wn
            A.append(a); R.append(row); meta.append((a, s))
    dL = eval_batch(S, np.array(A), np.array(R))
    C = np.zeros((len(slots), 77, 16))
    BIG = 1e3
    for (a, s), d in zip(meta, dL):
        wo = S.words[a, s]
        if wo % 32 == 0 or (wo ^ FL) % 32 == 0:   # zero pattern kept
            d = BIG
        C[slots.index(s), BANK[a], LOW[a]] = d
    # nonexistent cells of bank 76 (low >= 3): cost 0 (no address)
    return C


def best_pattern(C, H):
    """C: 77x16 costs. minimise sum C*[f(h)^g(l)] subject to H @ (f,g) = 0 (mod 2)."""
    Hf, Hg = H[:, :77].astype(np.int64), H[:, 77:].astype(np.int64)
    gonly = ~Hf.any(1)
    Gi = G.astype(np.int64)
    valid = np.ones(len(G), bool)
    for r in np.nonzero(gonly)[0]:
        valid &= (Gi @ Hg[r]) % 2 == 0
    Hf2, Hg2 = Hf[~gonly], Hg[~gonly]
    Cg = C @ G.T
    tot = C.sum(1)[:, None]
    Cf1 = tot - Cg
    best = np.minimum(Cg, Cf1).sum(0)
    best[~valid] = np.inf
    order = np.argsort(best)[:64]
    res = None
    for gi in order:
        if not np.isfinite(best[gi]): break
        f = (Cf1[:, gi] < Cg[:, gi]).astype(np.int64)
        pen = np.abs(Cf1[:, gi] - Cg[:, gi])
        val = best[gi]
        par = (Hf2 @ f + Hg2 @ Gi[gi]) % 2
        if par.any():
            cand = []
            for h in range(77):
                if (Hf2[:, h] == par).all(): cand.append((pen[h], (h,)))
            for h1 in range(77):
                for h2 in range(h1 + 1, 77):
                    if (((Hf2[:, h1] + Hf2[:, h2]) % 2) == par).all(): cand.append((pen[h1] + pen[h2], (h1, h2)))
            if not cand: continue
            c, hs = min(cand)
            for h in hs: f[h] ^= 1
            val += c
        if res is None or val < res[0]:
            res = (val, f.astype(np.uint8), gi)
    return res


L_start = S.L0
for rnd in range(rounds):
    t = time.time(); L_round = S.L0; nacc = 0
    for k in batches:
        cons = np.vstack([CHK[str(k)]] + ([CHK[str(k + 1)]] if k < 14 else [])).astype(np.uint8)
        for s in [5 * k + i for i in range(5)]:
            C = flip_costs([s])[0]
            r = best_pattern(C, cons)
            if r is None or r[0] >= -1e-7:
                continue
            val, f, gi = r
            g = G[gi].astype(np.uint8)
            mask = (f[BANK] ^ g[LOW]).astype(bool)
            wprev = S.words.copy(); Lb = S.L0
            neww = wprev.copy(); neww[mask, s] ^= FL
            S.apply(neww); act = S.L0 - Lb
            ok = act < 0
            if not ok:
                S.apply(wprev)
            else:
                nacc += 1
            P(f'  r{rnd} b{k} s{s}: pred {val:.3e} actual {act:.3e} {"ACC" if ok else "rej"} flips {int(mask.sum())} banks {int(f.sum())} g {gi:#06x} L {S.L0:.9f}')
    np.save(outp + '_words.npy', S.words)
    P(f'round {rnd}: dL round {S.L0 - L_round:.4e} total {S.L0 - L_start:.4e} accepted {nacc} leff@fixedW {S.parts0[0]:.9f} {time.time() - t:.0f}s')
    if S.L0 - L_round > -1e-6:
        break
d = S.words != w0
P(f'FINAL total dL {S.L0 - L_start:.6e} words changed {int(d.sum())} (bit-0 flips; live {int((d & S.live).sum())})')
