"""cases.py: enumerate the 1/64 classically-selected fixup cases, extract each case's phase function."""
import numpy as np, kmb, dump, pickle, random, collections, sys
exec(open('stats.py').read().split('k=kmb.read')[0].replace('sys.argv[1] if len(sys.argv)>1 else ', ''))
p = ex / ns
tset = set(op[(p > 0.012) & (p < 0.02)].tolist())
k = dump.opener()
o = np.array(sorted(tset))
grp = np.split(o, np.flatnonzero(np.diff(o) > 3000) + 1)
cases = []  # (push_pos, pop_pos+1, ops list, toffoli positions)
for g in grp:
    a, b = int(g[0]) - 3000, int(g[-1]) + 3000
    stack = []; cur = {}
    for r in dump.gen(k, a, b):
        pos, name, args, c = r
        for s in stack: cur[s].append(r)
        if name == 'PUSH_CONDITION':
            stack.append(pos); cur[pos] = [r]
        elif name == 'POP_CONDITION':
            if stack:
                s = stack.pop(); body = cur.pop(s)
                tofs = [x[0] for x in body if x[1] in ('CCX', 'CCZ', 'CSWAP')]
                if tofs and all(t in tset for t in tofs) and not any(x[1] == 'PUSH_CONDITION' for x in body[1:]):
                    cases.append((s, pos + 1, body, tofs))
        if name in ('CCX', 'CCZ', 'CSWAP') and pos in tset and not stack:
            print('toffoli outside block', pos)
print('cases', len(cases), collections.Counter(len(c[3]) for c in cases))
pickle.dump(cases, open('data/cases.pkl', 'wb'))
