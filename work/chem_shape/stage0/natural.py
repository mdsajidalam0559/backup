# Natural "block-maximal" shapes: inner cost ~ R*C*ceil((B+1)/16); qubits drop by 15 when B <= 64 (b2 17).
import sys
sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/work/chem_shape/stage0")
from sweep import cost, V22
rows = []
for R in range(9, 27):
    for B in (47, 48, 63, 64, 79, 80, 95, 111, 127):
        for C in range(16, 50):
            if not (380 <= R * C <= 470 and R * B >= 1000):
                continue
            c = [cost(R, B, C, 7, L) for L in (3304, 3395, 3468)]
            if c[0] is None:
                continue
            rows.append((c[0]["cost"] / V22 - 1, R, B, C, c))
rows.sort()
print("shape        vec terms weights  d3304   d3395   d3468   T     Q  HB heurT")
seen = set()
for d, R, B, C, c in rows:
    if R * B < 1080: continue
    print(f"({R},{B},{C})".ljust(12), f"{R*B:4d} {R*C:4d} {R*B*C:6d}", "  ".join(f"{100*(x['cost']/V22-1):+6.2f}%" for x in c),
          f"{c[0]['T']:.0f} {c[0]['Q']} {c[0]['hb']} {c[0]['heurT']}")
