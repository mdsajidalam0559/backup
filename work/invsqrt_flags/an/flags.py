import sys, numpy as np
sys.path.insert(0, 'an')
import kmsim
ops, regs = kmsim.parse(open('an/base.kmx').read())
sim = kmsim.Sim(ops, regs['x'])
xs = sim.xs
bl = np.floor(np.log2(xs.astype(np.float64))).astype(np.int64) + 1
k = (22 - bl) // 2
fv = [kmsim.pack_bits((k >> i) & 1) for i in range(4)]
d = np.load('an/base_live.npz'); c = d['hist'].sum(1); tof = d['tof']
# track which wire holds each flag
holder = {}
events = []
state_ok = [None]*4
for i, (kind, a, cond, ang, ln) in enumerate(ops):
    sim.step(i)
    qa = [w for w in a if w.startswith('q')]
    for w in qa:
        v = sim.get(w)
        for f in range(4):
            if np.array_equal(v, fv[f]): holder[w] = f
            elif holder.get(w) == f: del holder[w]
    touched = [w for w in qa if w in ('q22','q23','q24','q25') or w in holder]
    if touched:
        events.append((i, kind, a, cond, c[i], c[i+1], tof[i+1], dict(holder)))
import pickle
pickle.dump(events, open('an/flag_events.pkl', 'wb'))
print(len(events))
