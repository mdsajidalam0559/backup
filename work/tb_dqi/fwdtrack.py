"""fwdtrack.py A B q [q2 ...]: follow values starting on wires q.. after op A through unconditioned SWAPs up to op B;
print every other op touching a tracked value (with depth)."""
import sys, os, dump, collections
k = dump.opener(os.environ.get('KMB'))
A, B = int(sys.argv[1]), int(sys.argv[2])
loc = {int(x): 'v%s' % x for x in sys.argv[3:]}   # wire -> value name
d = 0; cnt = collections.Counter()
for p, nm, args, c in dump.gen(k, A + 1, B + 1):
    if nm == 'PUSH_CONDITION': d += 1; continue
    if nm == 'POP_CONDITION': d -= 1; continue
    qs = [v for t, v in args if t == 'q']
    hit = [q for q in qs if q in loc]
    if not hit: continue
    if nm == 'SWAP' and c is None and d == 0:
        a, b = qs; va, vb = loc.pop(a, None), loc.pop(b, None)
        if va: loc[b] = va
        if vb: loc[a] = vb
        continue
    tag = ','.join(f'{loc[q]}@q{q}' for q in hit)
    cnt[(nm, c is not None or d > 0)] += 1
    if os.environ.get('VERBOSE') or nm not in ('CZ',):
        print(p, nm, ' '.join(f'q{q}' for q in qs), ('if b%d' % c) if c is not None else '', 'depth', d, '|', tag)
print('summary', dict(cnt), 'final locations', loc, file=sys.stderr)
