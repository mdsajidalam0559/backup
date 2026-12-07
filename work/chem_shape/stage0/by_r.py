import sys, math
sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/work/chem_shape/stage0")
sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/data/verifiers")
from sweep import cost, V22
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1, QR
# For each R: cheapest (B,C) with vectors>=VMIN and terms>=TMIN, plus the breakdown.
for vmin, tmin in [(1143, 414), (1080, 414)]:
    print(f"== vectors>={vmin}, terms>={tmin}, brot 7, L_ref 3304 / 3468 ==")
    for R in range(1, 25):
        best = None
        for B in range(math.ceil(vmin / R), math.ceil(vmin / R) + 40):
            C = math.ceil(tmin / R)
            c = cost(R, B, C, 7, 3304)
            if c and (best is None or c["cost"] < best[0]["cost"]):
                best = (c, B, C)
        if best is None:
            print(R, "none"); continue
        c, B, C = best
        m = SpinFreeData_V1(R=R, B=B, C=C, N=76, chi=10, beta=7)
        b2 = math.ceil(math.log2(B)) + 11
        k2 = m.find_qroam_size_to_minimize_global_temp_ancilla(b2)
        c2 = cost(R, B, C, 7, 3468)
        print(f"R={R:2d} ({R},{B},{C}) vec={R*B} terms={R*C} weights={R*B*C:6d}  d3304={100*(c['cost']/V22-1):+6.2f}% "
              f"d3468={100*(c2['cost']/V22-1):+6.2f}%  outer={m.outer_state_prep()} inner={m.inner_state_prep()} k2={k2} Q={c['Q']} HB={c['hb']}")
