"""Free-wire count (exact-ANF idle-zero wires, tb_dqi/tony/anf3.iv on 4b57) at each executed Toffoli, per stage."""
import numpy as np
from ex import load
iv = np.fromfile('/home/sajid/Work/google_quantum_ai/work/tb_dqi/tony/anf3.iv', dtype=np.dtype([('q', '<u4'), ('s', '<u8'), ('e', '<u8')]))
iv = iv[iv['e'] > iv['s']]
t = np.concatenate([iv['s'], iv['e']]).astype(np.int64); d = np.concatenate([np.ones(len(iv), np.int64), -np.ones(len(iv), np.int64)])
o = np.argsort(t, kind='stable'); t = t[o]; d = np.cumsum(d[o])
e, f, op, ns = load()
free = d[np.searchsorted(t, op, side='right') - 1]
R = [l.split() for l in open('runs/stage_ranges.txt') if len(l.split()) == 4]
R = [(int(a), int(b), n.split('/')[-1]) for a, b, _, n in R]
groups = {'FWD q_dec->F1': (19984073, 32403689), 'FWD F1->F2': (32456604, 33288022), 'FWD F2->scan': (33357836, 37470000),
          'SCAN': (37470000, 42451158), 'REV root->F3': (42451231, 46882281), 'REV F3->F4': (46902206, 49956141), 'REV return': (49977551, 69782140)}
print(f"{'stage':16s} {'exTof':>8s} | exec Toffolis at ops with free wires >= 1 / 2 / 4 / 8 / 16 / 32 ; median free")
for g, (a, b) in groups.items():
    m = (op >= a) & (op < b)
    ee = e[m]; fr = free[m]
    print(f'{g:16s} {ee.sum():8.0f} | ' + ' '.join(f'{ee[fr >= k].sum():8.0f}' for k in (1, 2, 4, 8, 16, 32)) + f'  ; {np.median(np.repeat(fr, 1)):.0f}')
