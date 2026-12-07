# SPEC v0 (2026-11-24): own invsqrt generator, FC-family chain with a 3-wire k code
Status: milestone-1 analysis done; RESULT = the target is not reachable in this family (see section 4).
Tags: [M] measured with own/model*.py / own/hocount.py on all 3,133,452 x; [E] estimate.

## 1. Chain (integer model own/model2.py; structure after ThemBones FC, Apache-2.0)
NORM n = x 4^k (k code: saturating 3 wires min(k,7) + k>=8 marker, rithvik-style) -> ROOT Q = isqrt(n >> 2(10-m))
(m+1 bits), d = 2Q+1 -> CENTRE delta = n - 4^(9-m) d^2 -> DIV1 theta = (delta << F1)/d (non-restoring) -> DIV2
P = (theta << F2)/d -> HO U = round(2^(w-m) (S(u)-1)), u = P/2^(F1+F2+2(9-m)), S = (1+u)^(-1/2) to u^4 ->
MAIN Y = round((2^(w+1+m) + 2^(m+1) U)/d), w rows -> END: 26/25-slot word routed by k, 33 rotations -> mirror.

## 2. Width law of the in-place feed divider [M on FC, derived]
Live positions during MAIN = rows_done + window (m+3) + feed_left = w + 1, plus the divisor v (m wires):
MAIN data width ~ w + m + 1 (+1 constant/sign). FC (m=7, w=26): 35 measured on k=0 lanes (formula 34-35).
36q (33 data + 3 k) therefore needs w + m <= 31; 37q (34 data) needs w + m <= 32.

## 3. Precision and cost per parameter [M]
| m | w | max err/tol (ideal HO, best DIVs) | HO XOR-bits to add (g=0..2) | verdict |
|---|---|---|---|---|
| 7 | 26 | 0.604 (F1 13, F2 9: D1 20, D2 20) | 45-69 (FC's real HO: 81 Toffoli) | = FC, MAIN 35 |
| 7 | 25 | 0.947 (D 20/20); 0.770 (D 22/24); floor 0.748 | ~45-69 | MAIN 34; needs a chain ~1.5x more exact than FC (FC adds 0.31 tol over ideal) |
| 6 | 26 | 0.604 (D 21/21) | 115 | MAIN 34; HO ~+80 fwd |
| 6 | 25 | 0.994 | 115 | infeasible margin |
| 5 | 26 | 0.494 (D 23/23) | 217-520 | MAIN 33; HO 3-6x FC |
| 6 | 24 / 7 | 24 | >1.4 | infeasible |
HO cost grows steeply as m shrinks because |u| < 2^-(m+1) and every monomial s_i s_j (s_l ..) above the 2^-26 level must
be added (own/hocount.py: m=7 D=19 F=26 -> 25-38 monomials; m=6 D=20 F=26 -> 60; m=5 D=22 F=27 -> 96-191).

## 4. Budget estimates and verdict [E, calibrated on FC's measured stage counts]
FC (39q): mean Toffoli 1379.4, A 1614.8. Static per stage NORM 52, ROOT 35, CENTRE 9, DIV1 124, DIV2 122, HO 81,
MAIN 193, END 123, UNDO 777.
- 36q (33 data): only (m=5, w=26) or (m=6, w=25) fit the width law. (6,25) fails precision; (5,26) needs HO ~3-6x FC
  (+150..400 fwd, x~2.3 with mirror) -> A >= ~1,900 >> 1,692. **36q: NO-GO in this family.**
- 37q (34 data): (m=7, w=25) or (m=6, w=26).
  (7,25): -1 MAIN row (-16 static) but +2/+4 DIV digits and HO guard bits to stay <= 1 tol (+60..90 static);
  rotations ~-4. A ~ 1,615 + 50..80 = 1,665..1,695 > 1,646.69.
  (6,26): HO +80 fwd (~+180 static), DIV/MAIN windows -1 (-40 static) -> A ~1,750.
  Both still need the k>=8 marker (3-wire k), which in FC-style MAIN costs ~8-10 ANDs per extraction [M, BUILD.md].
  **37q below 1,646.69: NO-GO (estimated 1,665-1,750).**
- The only known 37q design (rithvik's: 13-bit root + root extension + 7-bit divisor rows) also has 34 data wires;
  no public or modelled design reaches 33.
