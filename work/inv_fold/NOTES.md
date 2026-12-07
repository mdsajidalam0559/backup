# inv_fold: phase folding of T gates in invsqrt (v9 = bb676b95)

Base: `v9.kmx` (from work/v9/stage/invsqrt.kmb). kmx line = 1-based op index + 23 (header).
Op indices below are 1-based op numbers (kmx line − 23) unless stated "0-based".

## T-class terms (10 static, mean executed 5.50)
| op (1-based) | gate | context | P(exec) |
|---|---|---|---|
| 16640 | Z_POW q0 1.75 | top level | 1 | the weight-2^-2 rotation of the phase stage (LP landed on −1/4 exactly) |
| 32662/32663/32665 | T(q13) T(q14) CX T†(q14) CX = CS(q13,q14) | if b743 (c1) | 0.5 | gadget 1 |
| 34341/34342/34344 | CS(q20,q26) | if b743 (c2) | 0.5 | gadget 2 |
| 35289/35290/35292 | CS(q26,q13) after CX q18 into both | if b743 (c3) | 0.5 | gadget 3 |

Gadgets 1/2: S(v) [CS(a,b)] CCX a b v; S†(v⊕ab), all conditioned on c → net phase 4·c·v·ab (pi/4 units),
checked on lanes (`gadnet.py`): values {0,4}.  Gadget 3: S(u) CS(a⊕u, b⊕u) under c, with an MBU HMR of the
carry right after; net incl. its S's is {0,2,4,6}.
c1 = b743 at 32660 = XOR of HMR outcomes at ops 7812 (b519), 8157 (b539), 32437 (b742) → known from op 32437.
c2 = XOR of events at 7812, 32437.

## Tools
- `lanesim.py`: sampled-lane simulator (lane = x + random HMR outcomes), Python-int bitsets, phase mod 8,
  symbolic bit tracking.
- `terms.py`: lists T-class terms + contexts.  `gadnet.py`: net phase per gadget.
- `fold_quad.py LO HI NL`: GF2 test of Z-type target (gadget full phase v·ab) in Σ_t quad-span (top-level moments).
- `fold_z4.py LO HI NL`: Z4-module test (Σ_t Z4-lin(w_i) + 2·quad) for CS target (ab) and FULL target (2vab).

## Log
- [window 32437–36000, 8192 lanes, top-level moments] GF2: FULL targets of g1,g2 not in span (rank 1958/4126).
  Z4: CS targets g1,g2,g3 not in module; FULL g1,g2 not.  (in-block moments with fresh-bit masks saturate lanes.)
- [whole tail 32437–60767, 65,536 lanes, forced r519=r539=0, r742=1 so c1=c2=c3=1; all full-mask moments incl.
  b743 blocks] `feed.py | gf2stream` (C engine): rank 13,769 (≪ lanes); gadget-1 FULL, gadget-2 FULL and the joint
  t1^t2 NOT in Σ_t Q_t; positive control in, negative control out.  ⇒ no Clifford-only replacement of g1/g2.
- Gadget conditions as XOR of HMR outcomes (`csym.py`): c1 = r(7812,b519) ⊕ r(8157,b539) ⊕ r(32437,b742),
  c2 = r519 ⊕ r742, c3 = r539 ⊕ r742.  All three serve the deferred fix-up of `HMR q18 b742` (op 32437), which
  erases a quotient digit g (g in span 8348–13627 and 18415–32437; quadratic in the other wires only at 8378–8382).
- v and p coexist (CZ-able) only in the forward divider (g1: 8342–8346, g2: 8143–8147), before r742 exists.
  Early parts 4·e·v·p (e = r519/r539 parts) could move there as free CZs, but the late part 4·r742·v·p keeps P=1/2,
  so no saving from the split.
- Gadget 3: p3 = (a⊕u)(b⊕u) is NOT in the GF2 union span of all wire values ever (`linunion.py`) ⇒ its CS is
  mod-2 obstructed: no Clifford rewrite with existing values, whatever moments are used.
- No free wire during gadgets 1/2 (`freew.py`, `affrank.py`: width 37, no affine-redundant wire) ⇒ the
  "CCX into a clean ancilla + CZ + HMR" replacement is impossible at Q=37.
- (c) `tdeps.py`: GF2 dependencies among the 10 T functions + 33 rotation functions + 1 are ONLY the three internal
  CS triples.  S/Z add even coefficients only ⇒ no cross-merge of T's is possible with any S/Z help; a CS goes 3T→0T
  only if CS ∈ Z4 module (= FULL test for g1/g2; obstructed for g3).  2 odd terms can never form a non-Clifford.
- (b) op-16640 T: argument w = [x ∉ {1,2,4..7,16..63}] (all x exact, `tw.py`); no rotation fires on w or ¬w; w not in
  GF2 span of rotation fns+1 and not in their real span (lstsq residual 1.0, `tw2.py`).  Freeing it off-grid makes it a
  34th rotation: +28.79 T = +266 cost (rot T = 28.97 at eps 1.888e-13).  Clear negative.
