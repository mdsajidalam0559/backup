"""casefn.py A B: simulate ops [A,B) (one case body, PUSH/POP ignored) on all assignments of the qubits read
before written; HMR outcomes enumerated over 2 random choices; print input wires, phase truth table, ANF degree."""
import sys, itertools, random, dump
k = dump.opener()
ops = list(dump.gen(k, int(sys.argv[1]), int(sys.argv[2])))
written, inputs = set(), []
for p, name, args, c in ops:
    qs = [v for t, v in args if t == 'q']
    if name in ('R', 'HMR'):
        written.add(qs[0]); continue
    if name in ('CX',): rd, wr = [qs[0]], [qs[1]]
    elif name == 'CCX': rd, wr = qs[:2], [qs[2]]
    elif name in ('SWAP',): rd, wr = qs, qs
    elif name == 'X': rd, wr = [], qs
    elif name == 'CSWAP': rd, wr = qs, qs[1:]
    else: rd, wr = qs, []
    for q in rd + wr:
        if q not in written and q not in inputs: inputs.append(q)
    written.update(wr)
def run(xv, rng):
    st = {q: (xv >> i) & 1 for i, q in enumerate(inputs)}
    bits = {}; ph = 0; tof = 0
    for p, name, args, c in ops:
        if name in ('PUSH_CONDITION', 'POP_CONDITION', 'INFO_TAG'): continue
        if c is not None and not bits.get(c, 0): continue
        qs = [v for t, v in args if t == 'q']; g = lambda q: st.get(q, 0)
        if name == 'CX': st[qs[1]] = g(qs[1]) ^ g(qs[0])
        elif name == 'X': st[qs[0]] = g(qs[0]) ^ 1
        elif name == 'SWAP': st[qs[0]], st[qs[1]] = g(qs[1]), g(qs[0])
        elif name == 'CCX': st[qs[2]] = g(qs[2]) ^ (g(qs[0]) & g(qs[1])); tof += 1
        elif name == 'CCZ': ph ^= g(qs[0]) & g(qs[1]) & g(qs[2]); tof += 1
        elif name == 'CZ': ph ^= g(qs[0]) & g(qs[1])
        elif name == 'Z': ph ^= g(qs[0])
        elif name == 'NEG': ph ^= 1
        elif name == 'R': st[qs[0]] = 0
        elif name == 'HMR':
            r = rng.randint(0, 1); ph ^= r & g(qs[0]); st[qs[0]] = 0; bits[[v for t, v in args if t == 'b'][0]] = r
        elif name in ('BIT_STORE0',): bits[args[0][1]] = 0
        elif name in ('BIT_STORE1',): bits[args[0][1]] = 1
        elif name in ('BIT_INVERT',): bits[args[0][1]] = bits.get(args[0][1], 0) ^ 1
        else: raise SystemExit(name)
    return ph, tuple(st.get(q, 0) for q in inputs), tuple(v for q, v in st.items() if q not in inputs), tof
n = len(inputs)
tts = []
for seed in range(4):
    rng = random.Random(seed); tt = []
    for xv in range(1 << n):
        ph, out, anc, tof = run(xv, rng)
        assert out == tuple((xv >> i) & 1 for i in range(n)), 'inputs changed'
        assert not any(anc), 'ancilla dirty'
        tt.append(ph)
    tts.append(tt)
assert all(t == tts[0] for t in tts), 'phase depends on HMR outcomes'
tt = tts[0]
# ANF
a = tt[:]
for i in range(n):
    for x in range(1 << n):
        if x >> i & 1: a[x] ^= a[x ^ (1 << i)]
deg = max((bin(x).count('1') for x in range(1 << n) if a[x]), default=-1)
print('inputs', inputs, 'toffolis', tof, 'deg', deg)
print('tt', ''.join(map(str, tt)))
