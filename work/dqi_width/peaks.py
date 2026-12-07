"""Peak structure from an anf .iv file (idle-zero intervals {u32 q, u64 s, u64 e}: wire q zero & untouched on ops s..e-1).
free(t) = #intervals covering t. Prints maximal ranges with free==0 (the 900-wide moments) and stats."""
import sys, numpy as np
iv = np.fromfile(sys.argv[1], dtype=np.dtype([('q', '<u4'), ('s', '<u8'), ('e', '<u8')]))
iv = iv[iv['e'] > iv['s']]
NOPS = int(sys.argv[2]) if len(sys.argv) > 2 else int(iv['e'].max())
ev_t = np.concatenate([iv['s'], iv['e']]).astype(np.int64)
ev_d = np.concatenate([np.ones(len(iv), np.int64), -np.ones(len(iv), np.int64)])
o = np.lexsort((ev_d, ev_t)); ev_t, ev_d = ev_t[o], ev_d[o]
# collapse same-time events
ut, idx = np.unique(ev_t, return_index=True)
dsum = np.add.reduceat(ev_d, idx)
free = np.cumsum(dsum)  # free count on [ut[i], ut[i+1])
ends = np.append(ut[1:], NOPS)
starts = ut
# prefix before first event
pre = [(0, int(ut[0]), 0)] if ut[0] > 0 else []
segs = pre + [(int(a), int(b), int(f)) for a, b, f in zip(starts, ends, free) if b > a]
z = [(a, b) for a, b, f in segs if f == 0]
# merge adjacent
m = []
for a, b in z:
    if m and m[-1][1] == a: m[-1][1] = b
    else: m.append([a, b])
tot = sum(b - a for a, b in m)
print('intervals', len(iv), 'peak ranges', len(m), 'peak ops', tot)
hist = {}
for a, b, f in segs:
    hist[min(f, 10)] = hist.get(min(f, 10), 0) + (b - a)
print('ops by free count (10=10+):', dict(sorted(hist.items())))
np.save(sys.argv[3] if len(sys.argv) > 3 else 'peaks.npy', np.array(m, dtype=np.int64))
lens = np.array([b - a for a, b in m])
print('range length quantiles', np.percentile(lens, [0, 50, 90, 99, 100]) if len(lens) else None)
for a, b in m[:20]: print(a, b, b - a)
print('...'); 
for a, b in m[-10:]: print(a, b, b - a)
