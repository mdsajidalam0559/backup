"""chem7: shortest-path chain over loader variants (idea: goodpjw2008's dead-word loader chain DP, public notebook).
Loader k of family F is modelled as register ^= D_F,k(address), D_F,k = W_F,k ^ W_F,k-1 (checked afterwards by the
official simulation). A chain is valid when after every loader the register equals the target table's words on every
LIVE cell of that batch (target = pub33102's submission.npz words, ozertuu's table fc4b4c01)."""
import sys, numpy as np, hashlib
sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/work/chem7/tbtools")
from r62_chem_cache_dead import dead_mask
ROOT = "/home/sajid/Work/google_quantum_ai"
z = np.load(f"{ROOT}/work/chem7/chain/fam_words.npz")
names = sorted({k[2:] for k in z.files if k.startswith("W_")})
extra = sys.argv[1:]          # NAME=fam_words-like npz with W_NAME / T_NAME / H_NAME (own variants)
F = {n: (z[f"W_{n}"].astype(np.int64), z[f"T_{n}"], z[f"H_{n}"]) for n in names}
for e in extra:
    zz = np.load(e)
    for k in zz.files:
        if k.startswith("W_"):
            n = k[2:]; F[n] = (zz[f"W_{n}"].astype(np.int64), zz[f"T_{n}"], zz[f"H_{n}"])
t = np.load(f"{ROOT}/external/pub33102/unz/dfthcsos/submission.npz")
Tw = t["angle_words"].astype(np.int64); edges = t["tree_edges"]
live = ~dead_mask(Tw, edges, 7)
T = Tw.reshape(1219, 15, 5).transpose(1, 0, 2); L = live.reshape(1219, 15, 5).transpose(1, 0, 2)
for n, (W, c, h) in F.items():
    bad = int(((W != T) & L).sum())
    print(f"{n:8s} live mismatches vs target {bad}")
# variants per k: distinct (hash) loaders
V = []
for k in range(15):
    seen = {}
    for n, (W, c, h) in F.items():
        D = W[k] ^ (W[k - 1] if k else 0)
        key = (h[k], hashlib.sha1(D.tobytes()).hexdigest())
        if key not in seen:
            seen[key] = (n, int(c[k]), D)
    V.append(list(seen.values()))
    print(k, [(n, c) for n, c, _ in V[k]])
# DP over error states e_k = r_k ^ T_k (zero on live cells of batch k)
states = {b"": (0, [], np.zeros((1219, 5), np.int64))}      # key -> (cost, choice, register)
for k in range(15):
    new = {}
    for key, (cost, ch, r) in states.items():
        for n, c, D in V[k]:
            r2 = r ^ D
            e = r2 ^ T[k]
            if np.any(e[L[k]] != 0):
                continue
            kk = e.tobytes()
            if kk not in new or new[kk][0] > cost + c:
                new[kk] = (cost + c, ch + [n], r2)
    states = new
    best = min(v[0] for v in states.values()) if states else None
    print(f"k{k}: {len(states)} states, best partial {best}", flush=True)
res = sorted(states.values(), key=lambda v: v[0])
for cost, ch, r in res[:5]:
    print(cost, ch)
np.save(f"{ROOT}/work/chem7/chain/best_choice.npy", np.array(res[0][1]))
