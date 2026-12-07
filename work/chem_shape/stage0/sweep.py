"""Stage 0: joint (R,B,C,brot) payoff sweep vs v22 with the official heuristic_costs.

cost = lam * T * Q,  T = 2*L(shape) + heuristic_toffoli,  Q = heur_persistent + 5*brot + max(heur_temp, angle_temp).
Loader model L = L_ref - s*(77 - HB), HB = ceil((76 + R*B)/16) 16-address blocks, s = 15 Toffoli/pass per block
(measured slope ~1.0 per block per loader: loaderlab_10bit A=1219/934/791 -> 267/249/240 at k=8).
L_ref levels: 3304 = goodpjw dead-word loaders (v22, NOT buildable for a new table today),
              3395 = pub33 chain level, 3468 = ThemBones port4 level (our port reproduces it).
brot 8 loaders: words are 8 bits (NOUT 40 vs 35); use the last measured 8-bit family 4025/pass (marculera) scaled.
"""
import math, sys, itertools
sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/data/verifiers")
from dfthcsos.verify import heuristic_costs

V22 = 249055638.41120735
LAM = 46.914265609392686
N = 76

def cost(R, B, C, brot, Lref, lam=LAM, slope=15):
    try:
        h = heuristic_costs(N, R, B, C, brot)
    except Exception:
        return None
    rows = N + R * B
    hb = math.ceil(rows / 16)
    sel = math.ceil(math.log2(rows))
    L = Lref - slope * (77 - hb)
    T = h["toffoli"] + 2 * L
    angle_temp = 128 - sel - 5 * brot
    Q = h["persistent_qubits"] + 5 * brot + max(h["temporary_qubits"], angle_temp)
    return dict(T=T, Q=Q, cost=lam * T * Q, rows=rows, hb=hb, heurT=h["toffoli"], temp=h["temporary_qubits"],
                pers=h["persistent_qubits"], L=L)

if __name__ == "__main__":
    # sanity: reproduce v22
    c = cost(9, 127, 46, 7, 3304)
    print("v22 check", c["T"], c["Q"], round(c["cost"], 3), "official 13108 405", V22)
    res = []
    for brot in (6, 7, 8):
        for R in range(5, 17):
            for B in range(48, 200):
                for C in range(16, 100):
                    Lref = {6: 3304 * 6 / 7, 7: 3304, 8: 4025}[brot]
                    c = cost(R, B, C, brot, Lref)
                    if c is None:
                        continue
                    res.append((c["cost"] / V22 - 1, R, B, C, brot, c))
    # Accuracy proxies relative to ThemBones (9,127,46): vectors 1143, terms 414.
    print("\n== brot 7, L_ref 3304 (goodpjw level), shapes with vectors >= V and terms >= T, cheapest ==")
    for vmin, tmin in [(1143, 414), (1100, 414), (1080, 400), (1080, 414), (1000, 400), (1143, 400), (1200, 440)]:
        best = sorted([r for r in res if r[4] == 7 and r[1]*r[2] >= vmin and r[1]*r[3] >= tmin])[:6]
        print(f"vectors>={vmin} terms>={tmin}:")
        for d, R, B, C, brot, c in best:
            print(f"   ({R},{B},{C}) b{brot}  d={100*d:+.2f}%  T={c['T']:.0f} Q={c['Q']} heurT={c['heurT']} temp={c['temp']} HB={c['hb']} vec={R*B} terms={R*C}")
    print("\n== named candidates, three loader levels ==")
    names = [(9,127,46,7),(10,108,42),(10,108,40),(10,110,41),(10,110,42),(11,100,38),(9,110,46),(9,108,46),(9,104,46),
             (10,104,42),(10,100,42),(11,104,38),(12,96,35),(9,120,46),(9,112,46),(9,111,46),(10,111,42),(10,112,42),
             (8,143,52),(8,127,52),(9,127,44),(9,127,42),(9,127,40),(10,127,40),(8,136,50)]
    for s in names:
        s = s if len(s) == 4 else s + (7,)
        out = [f"({s[0]},{s[1]},{s[2]}) b{s[3]}"]
        for Lref in (3304, 3395, 3468):
            c = cost(*s, Lref)
            out.append(f"L{Lref}:{100*(c['cost']/V22-1):+6.2f}%")
        c = cost(*s, 3304)
        out.append(f"heurT={c['heurT']} Q={c['Q']} HB={c['hb']} vec={s[0]*s[1]} terms={s[0]*s[2]}")
        print("  ".join(out))
    # brot 8 best and brot 6 best for reference
    for b in (6, 8):
        best = sorted([r for r in res if r[4] == b and r[1]*r[2] >= 1000 and r[1]*r[3] >= 350])[:3]
        for d, R, B, C, brot, c in best:
            print(f"brot{b} ({R},{B},{C}) d={100*d:+.2f}% T={c['T']:.0f} Q={c['Q']}")
