# delete CCX i (target t) and neutralise the next HMR on t by forcing its outcome bit to 0 (BIT_STORE0) -> screen
import numpy as np
from sim75 import *
h, ops = parse('base.kmx')
xs = sample_x(1 << 11, seed=4)
ph0 = Sim(xs, 37, 'rand', 1).run(ops).phase()
hits = 0; tested = 0
for i, op in enumerate(ops):
    if op[0] != 'CCX': continue
    t = op[1][2]
    j = next((k for k in range(i + 1, len(ops)) if t in ops[k][1]), None)
    if j is None or ops[j][0] != 'HMR':
        continue   # target used before being measured -> not this class
    tested += 1
    new = [list(o) for o in ops]
    new[j] = ['BIT_STORE0', (), ops[j][2], ops[j][3], None]
    del new[i]
    ok = True
    for mode, seed in (('rand', 1), ('rand', 2)):
        s = Sim(xs, 37, mode, seed).run(new)
        xok, d = s.final_ok()
        if not xok or d or not np.array_equal(s.phase(), ph0): ok = False; break
    if ok:
        hits += 1; print('HIT', i, op_text(op), 'hmr', j)
print('tested', tested, 'hits', hits)
