import sys; sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/solver")
from count import best
from functools import lru_cache
def cost(o, l, extra):
    r = best(o, l, extra=extra)
    return (r[0], r[1]) if r else (None, None)
print('B3-like (8,12) extra 0/50/88/150:', [cost(8, 12, e) for e in (0, 50, 88, 150)])
print('(8,13) extra 0/63/100/200:', [cost(8, 13, e) for e in (0, 63, 100, 200)])
res = []
for o1 in range(6, 11):
    for o2 in range(6, 11):
        o3 = 24 - o1 - o2
        if o3 < 5 or o3 > 12: continue
        V1, N1 = cost(o1, 13, 0)
        if N1 is None: continue
        for dead2 in (0, 31):
            v2 = (N1 + dead2) // 75; e2 = ((N1 + dead2) - 75 * v2) * o2
            V2, N2 = cost(o2, 13 - v2, e2)
            if N2 is None: continue
            v3 = (N1 + N2) // 75; e3 = ((N1 + N2) - 75 * v3) * o3
            V3, N3 = cost(o3, 13 - v3, e3)
            if N3 is None: continue
            res.append((N1 + N2 + N3, (o1, o2, o3), dead2, (V1, V2, V3), (v2, v3)))
for r in sorted(res)[:15]: print(r)
