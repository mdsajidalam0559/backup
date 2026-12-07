"""touch.py LO HI: per wire, busy fraction, #ops touching it (non-diag / diag), first/last touch in [LO,HI)."""
import sys, numpy as np
from sim75 import parse
h, ops = parse('base_c.kmx'); d = np.load('wm_c.npz'); busy = d['busy']
lo, hi = int(sys.argv[1]), int(sys.argv[2])
bits = ((busy[lo:hi, None] >> np.arange(37, dtype=np.uint64)) & np.uint64(1)).astype(bool)
DIAG = ('Z', 'CZ', 'CCZ', 'Z_POW')
for q in range(37):
    tw = [i for i in range(lo, hi) if q in ops[i][1] and ops[i][0] not in DIAG and ops[i][0] not in ('PUSH_CONDITION','POP_CONDITION')]
    tgt = [i for i in tw if ops[i][1][-1] == q or ops[i][0] in ('CSWAP','SWAP','HMR','X')]
    ctl = len(tw) - len(tgt)
    print('w%-2d busy %.2f  writes %4d  ctl-uses %4d  first-write %6s last-write %6s' % (q, bits[:, q].mean(), len(tgt), ctl, tgt[0] if tgt else '-', tgt[-1] if tgt else '-'))
