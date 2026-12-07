"""Cost sweep for 7-bit DF-THC shapes with two loader models (official heuristic_costs for the rest)."""
import math, sys
sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/data/verifiers")
from dfthcsos.verify import heuristic_costs
LAM = 46.928463
def cost(R, B, C, brot=7, model="lin"):
    h = heuristic_costs(76, R, B, C, brot)
    rows = 76 + R * B
    hb = math.ceil(rows / 16)
    if model == "lin":
        L = 3468 * rows / 1219
    else:                       # high cache ~ (HB-9) ANDs of ~231 per loader
        L = 3468 * (1 - 68 / 231.2) + 15 * (hb - 9) * (77 - 9) / 68 * 68 / 68
        L = 3468 - 15 * 68 + 15 * (hb - 9)
    T = h["toffoli"] + 2 * L
    Q = h["persistent_qubits"] + 5 * brot + max(h["temporary_qubits"], 82)
    return T, Q, LAM * T * Q, rows, hb
base = cost(9, 127, 46)[2]
print("shape        rows HB   T_lin   Q  dLin%   T_blk dBlk%  vectors terms")
for s in [(9,127,46),(9,110,46),(9,110,47),(9,110,48),(9,110,50),(10,110,42),(10,110,44),(10,108,42),(10,110,41),(11,100,38),(11,110,38),(8,110,52),(9,104,46)]:
    T, Q, c, rows, hb = cost(*s)
    Tb, Qb, cb, _, _ = cost(*s, model="blk")
    print(f"{str(s):12s} {rows:5d} {hb:3d} {T:7.0f} {Q:4d} {100*(c/base-1):+6.2f} {Tb:7.0f} {100*(cb/base-1):+6.2f}  {s[0]*s[1]:5d} {s[0]*s[2]:4d}")
h = heuristic_costs(76, 9, 127, 46, 7); print("ThemBones heuristic", h["toffoli"], h["persistent_qubits"], h["temporary_qubits"])
h = heuristic_costs(76, 10, 108, 42, 7); print("(10,108,42) heuristic", h["toffoli"], h["persistent_qubits"], h["temporary_qubits"])
