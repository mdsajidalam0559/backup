import sys; sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/work/loader_attack/s7")
from zan2 import *
def rank1(R):
    o, l, V = R['o'], R['l'], R['V']; Vm = V.reshape(len(V), o, l); out = []
    for ui in range(1, 2 ** o):
        u = vec(ui, o); K = nullspace(np.einsum('o,vol->vl', u, Vm) & 1)
        for x in K: out.append((ui, ''.join(map(str, x))))
    return out
if __name__ == '__main__':
    k = int(sys.argv[1]); S, B, res = spaces(k)
    for b in map(int, sys.argv[2:]):
        R = reduced(k, b, S, B, res); r1 = rank1(R)
        from collections import Counter
        xs = Counter(x for _, x in r1)
        print(f'k{k} block{b}: rank-1 elements (u,x): {len(r1)}; distinct x: {len(xs)}; most common x:', xs.most_common(6))
        us = Counter(u for u, _ in r1); print('   u with most x:', [(f"{u:0{R['o']}b}", c) for u, c in us.most_common(5)])
