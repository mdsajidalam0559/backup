#!/usr/bin/env python3
"""feed.py -- stream GF2 generators (products of coexisting wire values at full-mask moments) to gf2stream.

usage: feed.py LO HI NL [CPSTEP] | ./gf2stream
Lanes: x random (+ small x), HMR outcomes random except forced r519 = r539 = 0, r742 = 1 (ops 7812, 8157, 32437,
1-based), so the three gadget conditions c1 = c2 = c3 = 1 on every lane.
Targets: 0: v1*p1 (gadget 1 full), 1: v2*p2 (gadget 2 full), 2: t0^t1, 3: positive control, 4: negative control.
"""
import struct
import sys

from lanesim import LaneSim, sim

LO, HI, NL = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
CPSTEP = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
FORCE = {7811: 0, 8156: 0, 32436: 1}  # 0-based op index -> forced outcome
OMEGA = int(sys.argv[6]) if len(sys.argv) > 6 else None  # uniform per-event outcomes (one assignment for all lanes)


class FSim(LaneSim):
    cur = -1

    def rand(self):
        r = super().rand()
        if self.cur in FORCE:
            return self.ones if FORCE[self.cur] else 0
        if OMEGA is not None:
            return self.ones if (hash((OMEGA, self.cur)) & 1) else 0
        return r

    def step(self, op, i=None):
        self.cur = i
        super().step(op, i)


hdr, ops = sim.parse('/home/sajid/Work/google_quantum_ai/work/inv_fold/v9.kmx')
s = FSim(nl=NL)
nbytes = (s.n + 63) // 64 * 8
T = {}
for i, op in enumerate(ops[:34345]):
    if i == 32660:
        T['v1'] = s.W[5]; assert s.mask(op) == s.ones
    if i == 32661:
        T['a1'] = s.W[13]
    if i == 32662:
        T['b1'] = s.W[14]
    if i == 34339:
        T['v2'] = s.W[13]; assert s.mask(op) == s.ones
    if i == 34340:
        T['a2'] = s.W[20]
    if i == 34341:
        T['b2'] = s.W[26]
    if i == 32660:
        T['x1'] = s.W[5] & s.W[16]
    if i == 32678:
        T['x2'] = s.W[5] & s.W[14]
    if i == 34000:
        T['x3'] = s.W[3] & s.W[7] & s.W[9]
    s.step(op, i)
t0 = T['v1'] & T['a1'] & T['b1']
t1 = T['v2'] & T['a2'] & T['b2']
targets = [t0, t1, t0 ^ t1, T['x1'] ^ T['x2'], T['x3']]
JOINT = int(sys.argv[7]) if len(sys.argv) > 7 else 0
ccx_ids = []
if JOINT:
    # joint 2->1 CS merge candidates: for each full-mask CCX u w -> z at op t >= LO, cubic C_t = z*u*w;
    # CS(u,w) at t could replace both late CS's iff t0 ^ t1 ^ C_t in sum of quad spans.
    s2 = FSim(nl=NL)
    for i, op in enumerate(ops[:HI]):
        if i >= LO and op[0] == 'CCX' and s2.mask(op) == s2.ones and op[3] is None:
            u, w, z = (s2.W[q] for q in op[1])
            targets.append(t0 ^ t1 ^ (u & w & z))
            ccx_ids.append(i + 1)
        s2.step(op, i)
    sys.stderr.write('ccx candidates %d: %s\n' % (len(ccx_ids), ccx_ids))
out = sys.stdout.buffer
out.write(struct.pack('<ii', nbytes // 8, len(targets)))
for t in targets:
    out.write(t.to_bytes(nbytes, 'little'))

INBLK = int(sys.argv[5]) if len(sys.argv) > 5 else 0
nlblk = set()
if INBLK:
    st = []
    for i, op in enumerate(ops):
        if op[0] == 'PUSH_CONDITION':
            st.append([i, 0])
        elif op[0] == 'POP_CONDITION':
            b, n = st.pop()
            if n:
                nlblk.update(range(b, i + 1))
        elif op[0] in ('CCX', 'CSWAP', 'HMR', 'CCZ'):
            for e in st:
                e[1] += 1
s = FSim(nl=NL)
seen = set()
lastkey = None
ngen = 0
for i, op in enumerate(ops):
    if i >= HI:
        break
    if i >= LO and (s.stack[-1] == s.ones or i in nlblk):
        m = s.stack[-1]
        key = tuple(s.W[:37]) + (m,)
        if key != lastkey:
            vals = [w & m for w in key[:37]] + [m]
            if lastkey is None or key[37] != lastkey[37]:
                changed = range(38)
            else:
                changed = [q for q in range(37) if key[q] != lastkey[q]]
            lastkey = key
            for a in changed:
                for b in range(38):
                    pr = vals[a] & vals[b]
                    if pr and pr not in seen:
                        seen.add(pr)
                        out.write(b'G' + pr.to_bytes(nbytes, 'little'))
                        ngen += 1
    if i >= LO and (i - LO) % CPSTEP == 0:
        out.write(b'C' + struct.pack('<i', i))
    s.step(op, i)
out.write(b'C' + struct.pack('<i', HI))
out.write(b'E')
out.flush()
sys.stderr.write('generators %d\n' % ngen)
