import numpy as np
from sim75 import *
from spanscan_lib import in_span, toint
h, ops = parse('base.kmx')
xs = sample_x(1 << 11, seed=3)
AT = 28357
recs = []
for mode, seed in (('rand', 1), ('rand', 2), ('zero', 0), ('one', 0)):
    s = Sim(xs, 37, mode, seed).run(ops, hi=AT)
    m = s.stack[-1] & s.bit(2190) & s.pad
    recs.append((s.S.copy(), m.copy(), s.pad.copy()))
for use_cond in (True, False):
    allw = np.concatenate([r[0] for r in recs], 1)
    allm = np.concatenate([r[1] if use_cond else r[2] for r in recs])
    ones = np.full(allw.shape[1], np.uint64(2**64 - 1), np.uint64)
    a, b, c = allw[18], allw[24], allw[22]
    basis, n = toint(list(allw) + [ones], allm)
    for name, t in (('maj', (a & b) ^ (b & c) ^ (c & a)), ('ab', a & b), ('bc', b & c), ('ca', c & a), ('abc', a & b & c)):
        (ti,), _ = toint([t], allm)
        print('cond' if use_cond else 'all', name, in_span(basis, ti), 'lanes', n)
