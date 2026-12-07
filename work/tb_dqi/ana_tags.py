import kmb, numpy as np, collections, sys
k = kmb.read('../tb_bundle/final/dqi.kmb')
ops = k.ops
tpos = np.flatnonzero(ops == 0x06)
istof = ((ops & 0x7C) == 0x30)
ctof = np.concatenate([[0], np.cumsum(istof, dtype=np.int64)])
np.save('data/tag_pos.npy', tpos)
# nesting
stack = []; agg = collections.defaultdict(lambda: [0, 0]); seq = []
for t, p in zip(k.tags, tpos.tolist()):
    if t.startswith('@enter:'):
        stack.append((t[7:], p))
    elif t.startswith('@exit:'):
        name, p0 = stack.pop(); assert name == t[6:], (name, t)
        path = '/'.join([s[0] for s in stack] + [name])
        a = agg[path]; a[0] += 1; a[1] += int(ctof[p] - ctof[p0])
        if len(stack) <= 1: seq.append((path, p0, p, int(ctof[p] - ctof[p0])))
for path, (n, c) in sorted(agg.items(), key=lambda x: -x[1][1])[:80]:
    print(f'{c:>8} {n:>6} {path}')
print('---- top-level sequence')
for s in seq[:200]: print(s)
