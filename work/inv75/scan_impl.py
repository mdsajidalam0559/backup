# local implication scan on Toffoli-like gates: constant/equal/implied controls => cheaper gate
import numpy as np, sys
from sim75 import *
h, ops = parse(sys.argv[1] if len(sys.argv) > 1 else 'base.kmx')
xs = sample_x(1 << 13)
flags = {}
def upd(i, key, v):
    flags.setdefault(i, {})
    flags[i][key] = flags[i].get(key, True) and v
for mode, seed in (('rand', 1), ('rand', 2), ('zero', 0), ('one', 0)):
    s = Sim(xs, 37, mode, seed)
    def hook(i, sm):
        op = ops[i]
        if op[0] not in TOF: return
        m = sm.stack[-1] if op[3] is None else sm.stack[-1] & sm.bit(op[3])
        m = m & sm.pad
        if not m.any(): 
            upd(i, 'never', True); return
        upd(i, 'never', False)
        S = sm.S
        if op[0] in ('CCX', 'CCZ'):
            ws = op[1][:2] if op[0] == 'CCX' else op[1]
            pairs = [(a, b) for k, a in enumerate(ws) for b in ws[k+1:]]
            for a in ws:
                upd(i, f'q{a}=0', not (S[a] & m).any()); upd(i, f'q{a}=1', not (~S[a] & m).any())
            for a, b in pairs:
                upd(i, f'q{a}==q{b}', not ((S[a] ^ S[b]) & m).any())
                upd(i, f'q{a}!=q{b}', not (~(S[a] ^ S[b]) & m).any())
                upd(i, f'q{a}->q{b}', not (S[a] & ~S[b] & m).any())
                upd(i, f'q{b}->q{a}', not (S[b] & ~S[a] & m).any())
            if op[0] == 'CCX':
                t = op[1][2]
                upd(i, 'and=0', not (S[ws[0]] & S[ws[1]] & m).any())
        else:
            c, a, b = op[1]
            upd(i, f'q{c}=0', not (S[c] & m).any()); upd(i, f'q{c}=1', not (~S[c] & m).any())
            upd(i, 'a==b', not ((S[a] ^ S[b]) & m).any())
            upd(i, 'swap-noop', not (S[c] & (S[a] ^ S[b]) & m).any())
    s.run(ops, hook=hook)
f = np.load('fires_base.npy') / 18366 if len(sys.argv) < 2 else None
n = 0
for i in sorted(flags):
    hits = [k for k, v in flags[i].items() if v and k != 'never' or (k == 'never' and v)]
    if hits:
        n += 1
        print(i, op_text(ops[i]), hits, '' if f is None else '%.3f' % f[i])
print('candidates', n)
