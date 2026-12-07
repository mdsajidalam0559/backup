"""prov.py T Q [steps]: follow the value of qubit Q just before op T backwards through SWAPs; print each event."""
import sys, os, dump, numpy as np
k = dump.opener(os.environ.get('KMB'))
T = int(sys.argv[1]); q = int(sys.argv[2]); steps = int(sys.argv[3]) if len(sys.argv) > 3 else 40
W = 300000
while steps > 0 and T > 0:
    a = max(0, T - W)
    ev = None
    for r in dump.gen(k, a, T):
        p, nm, args, c = r
        qs = [v for t, v in args if t == 'q']
        if nm in ('CZ', 'Z', 'CCZ'): continue
        if q in qs:
            if nm in ('CX',) and qs[0] == q: continue     # read only
            if nm in ('CCX',) and q != qs[2]: continue
            if nm == 'CSWAP' and qs[0] == q: continue
            ev = r
    if ev is None: T = a; continue
    print(dump.fmt(*ev), '| tracking q%d' % q, flush=True); steps -= 1
    p, nm, args, c = ev; qs = [v for t, v in args if t == 'q']
    if nm == 'SWAP' and c is None: q = qs[0] if qs[1] == q else qs[1]; T = p; continue
    if nm in ('CX', 'X'): T = p; continue   # XOR accumulation into q: keep tracking q (print sources)
    break
