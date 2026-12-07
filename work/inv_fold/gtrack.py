from lanesim import LaneSim, sim, popc
import collections
hdr, ops = sim.parse('v9.kmx')
s = LaneSim(nl=2048)
for i, op in enumerate(ops[:32436]): s.step(op, i)
g = s.W[18]
s = LaneSim(nl=2048)
hold = None; cnt = collections.Counter(); log = []
for i, op in enumerate(ops[:32437]):
    h = [q for q in range(37) if s.W[q] == g or s.W[q] == g ^ s.ones]
    if h != hold:
        log.append((i + 1, h)); hold = h
    if hold and len(hold) == 1 and hold[0] in op[1] and op[0] not in ('SWAP',):
        role = 'target' if op[1][-1] == hold[0] and op[0] in ('CX', 'CCX', 'X', 'HMR') else 'ctrl'
        cnt[(op[0], role, len(s.stack) - 1)] += 1
    s.step(op, i)
print(log[:20], '...', log[-10:])
print(cnt)
