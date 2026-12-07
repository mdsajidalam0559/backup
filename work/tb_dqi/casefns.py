import pickle, random, collections
cases = [c for c in pickle.load(open('data/cases.pkl', 'rb')) if len(c[3]) == 4]
def analyze(ops):
    written, inputs = set(), []
    for p, name, args, c in ops:
        qs = [v for t, v in args if t == 'q']
        if name in ('R', 'HMR'): written.add(qs[0]); continue
        if name == 'CX': rd, wr = [qs[0]], [qs[1]]
        elif name == 'CCX': rd, wr = qs[:2], [qs[2]]
        elif name == 'SWAP': rd, wr = qs, qs
        elif name == 'X': rd, wr = [], qs
        elif name == 'CSWAP': rd, wr = qs, qs[1:]
        else: rd, wr = qs, []
        for q in rd + wr:
            if q not in written and q not in inputs: inputs.append(q)
        written.update(wr)
    anc = sorted(written - set(inputs))
    def run(xv, rng):
        st = {q: (xv >> i) & 1 for i, q in enumerate(inputs)}; bits = {}; ph = 0
        for p, name, args, c in ops:
            if c is not None and not bits.get(c, 0): continue
            qs = [v for t, v in args if t == 'q']; g = lambda q: st.get(q, 0)
            if name == 'CX': st[qs[1]] = g(qs[1]) ^ g(qs[0])
            elif name == 'X': st[qs[0]] = g(qs[0]) ^ 1
            elif name == 'SWAP': st[qs[0]], st[qs[1]] = g(qs[1]), g(qs[0])
            elif name == 'CCX': st[qs[2]] = g(qs[2]) ^ (g(qs[0]) & g(qs[1]))
            elif name == 'CCZ': ph ^= g(qs[0]) & g(qs[1]) & g(qs[2])
            elif name == 'CZ': ph ^= g(qs[0]) & g(qs[1])
            elif name == 'Z': ph ^= g(qs[0])
            elif name == 'NEG': ph ^= 1
            elif name == 'R': st[qs[0]] = 0
            elif name == 'HMR':
                r = rng.randint(0, 1); ph ^= r & g(qs[0]); st[qs[0]] = 0; bits[[v for t, v in args if t == 'b'][0]] = r
            elif name == 'BIT_STORE0': bits[args[0][1]] = 0
            elif name == 'BIT_STORE1': bits[args[0][1]] = 1
            elif name == 'BIT_INVERT': bits[args[0][1]] = bits.get(args[0][1], 0) ^ 1
            else: raise SystemExit(name)
        return ph, tuple(st.get(q, 0) for q in inputs), any(st.get(q, 0) for q in anc)
    tts = []
    for seed in range(3):
        rng = random.Random(seed); tt = []
        for xv in range(1 << len(inputs)):
            ph, out, dirty = run(xv, rng)
            assert out == tuple((xv >> i) & 1 for i in range(len(inputs))) and not dirty
            tt.append(ph)
        tts.append(tt)
    assert tts[0] == tts[1] == tts[2]
    return inputs, anc, ''.join(map(str, tts[0]))
res = []
for s, e, body, tofs in cases:
    inner = body[1:-1]
    assert body[0][1] == 'PUSH_CONDITION' and body[-1][1] == 'POP_CONDITION'
    inputs, anc, tt = analyze(inner)
    res.append((s, e, body[0][3], inputs, anc, tt))
pickle.dump(res, open('data/casefns.pkl', 'wb'))
print(len(res), 'distinct tts', len(set(r[5] for r in res)), 'ninputs', collections.Counter(len(r[3]) for r in res), 'nanc', collections.Counter(len(r[4]) for r in res))
