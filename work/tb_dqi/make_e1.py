"""E1: rematerialized-phase fixup. HMR q21 (op 78295862) outcome is stored in b147494 (dead there) instead of
b143239; the conditioned block 78295863..78295925 (10-Toffoli zero-test phase fixup) is replaced by conditioned
resets of its ancillas; the phase (-1)^(m*q21) is paid by Z q13 if b147494 right after op 78296068, where q13 holds
exactly q21's measured value (GVN-exact form equality)."""
import sys, dump, kmbpatch
src = sys.argv[1]; out = sys.argv[2]
k = dump.opener(src)
H, B0, B1, REM = 78295862, 78295863, 78295926, 78296068
NEWB = 147494
ops = {p: (nm, args, c) for p, nm, args, c in dump.gen(k, H, B1)}
assert ops[H] == ('HMR', (('q', 21), ('b', 143239)), None), ops[H]
assert ops[B0] == ('PUSH_CONDITION', (), 143239) and ops[B1 - 1][0] == 'POP_CONDITION'
body = [ops[p] for p in range(B0 + 1, B1 - 1)]
assert not any(nm == 'PUSH_CONDITION' for nm, a, c in body)
anc = []
for nm, args, c in body:
    if nm == 'R' and args[0][1] not in anc: anc.append(args[0][1])
ntof = sum(nm in ('CCX', 'CCZ', 'CSWAP') for nm, a, c in body)
print('block toffolis', ntof, 'ancillas', anc)
rem = list(dump.gen(k, REM, REM + 1))[0]
assert rem[1:] == ('CX', (('q', 899), ('q', 13)), None), rem
patches = [
    (H, H + 1, [('HMR', (('q', 21), ('b', NEWB)), None)]),
    (B0, B1, [('PUSH_CONDITION', (), NEWB)] + [('R', (('q', q),), None) for q in anc] + [('POP_CONDITION', (), None)]),
    (REM, REM + 1, [rem[1:], ('Z', (('q', 13),), NEWB)]),
]
kmbpatch.patch(src, out, patches)
print('wrote', out)
