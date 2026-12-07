# Session 6 (algebraic MinRank attack on restart leaves) -- started 2026-11-25
Base: v18 (work/v18/stage/dfthcsos, 3,315/pass, official 249,473,887.66). Restart loaders k0,1,5,7,11 = maoxin 245/240.
Problem (from Session 5): B: F^30 x F^7 -> Q = F^210/C = F^59 bilinear (C = col space of the 210x151 high unfolding of T).
N products (s, plane Y) with all 2N pair vectors s(x)y independent and images inside a W of dim 2N-151 (codim m = 210-2N).
Dual: Phi = ann(W) = m-dim subspace of Psi = ann(C) (59 x 210); product (s,Y) fits iff Phi(s, y) = 0 for y in Y.

## CHECKPOINT (Kaggle kernels pushed in Session 6)
Poll: `.venv/bin/kaggle kernels status sajid0559/gfs6-NAME`; fetch: `.venv/bin/kaggle kernels output sajid0559/gfs6-NAME -p s6/kg/out_NAME`
(no input datasets; toy.py is embedded by kg/build_toy.py NAME kg/jobs_*.txt; results in res.jsonl, one JSON per job)
| kernel | runs | status | output |
|---|---|---|---|
| tq-a | E1 greedy: 32 random toys (8,4,20)..(20,6,90) + 28 planted toys, N vs count bound | COMPLETE, fetched | s6/kg/out_tq-a (res.jsonl) |
| tq-b | E1 SAT (toy.ks_model, cover=exact Z coverage, phi = KS cuts on/off), (8,4,20) N=14,13 random, planted 12,11; (10,4,24) N=17; 2400 cpu-s each | RUNNING at pause (left to finish) | NOT fetched yet -> s6/kg/out_tq-b |

## Log
- 2026-11-25: set up s6/. Reading s5 code (core.py, fastcand.py, greedy.py, kg/build.py).
- s6/toy.py: generic (e,d,h) instances (random_T, planted), slack() count (W form, k1: N=94 +83, 95 +420, 96 +756),
  voting greedy port (greedy), check/check_cover, ks_model (CryptoMiniSat: Phi chart X + products, optional exact
  coverage via Z). MEASURED local: greedy (8,4,20) -> 14 (bound 13, 3 seeds), (10,4,24) -> 18 (bound 16): same
  'bound + 1..2' picture as k1 (96 vs 94). Pure Phi model (no Z) returns DEGENERATE solutions in 0.2 s (dependent
  pair vectors) -> Phi constraints alone are useless; Z (exact coverage) needed. With Z, N=14 on (8,4,20) not solved
  in < 80 s locally (moved to Kaggle tq-b).

## Formulation (derived 2026-11-25, Session 6)
- W picture: B(s,y) = image of s(x)y in Q (59-dim). Product fits W iff P_W B(s, y) = 0 on Y. For a fixed W the 20x7
  matrix M_W(s) = Phi(s, .) must have rank <= 5 (2-dim kernel = Y): MinRank(K=30 vars, 20x7, r=5) per W -- trivial
  (guess kernel plane, 2667 linear solves). The HARD part is the unknown Phi (m x 59 chart X, 780 bits at m=20):
  joint system s_n^T Phi_i(X) y = 0 is TRILINEAR in (X, s_n, y_n): 780 + 95*(30+14) vars, 3,800 equations.
- Equivalent "simultaneous MinRank": for plane Y, L_Y(X) = [Phi(.,y1); Phi(.,y2)] is 40 x 30 AFFINE in X; product
  with plane Y exists iff rank L_Y(X) <= 29 (~10 bits). Need X with >= 95 deficient planes (with independence).
  Choice of plane set: C(2667,95) ~ 2^594; each condition ~10 bits: 780 + 594 - 950 = +424 (= Session 5 count).
  Fixed plane set: 2^-170 chance it admits X -> planes cannot be guessed; any algebraic attack must search them.
- Support-Minors / KS do not apply directly: MinRank target rank 29 of a 40x30 matrix in 780 vars (r huge), or
  rank 5 of a 20x7 matrix whose matrix space depends on the unknown X (not a fixed MinRank space).
- Structure does not help the count: g products sharing a plane cost g(10+g) bits vs 10g; sharing s (4-dim kernel)
  costs 80 eqs for 43.5 bits vs 82.8 for two separate products; planes confined to a subspace Y0 cannot cover C.

## IDEA outside the leaf model (ESTIMATE, not yet checked against the circuit emitter)
Operands may include the CURRENT WORD QUBITS (CX word -> address qubit, Toffoli, CX back; needs c.s = 0 for the
operand word-combination c vs the product's fan-out s, else unload fails). Restart loader k>=1 starts with words =
W_{k-1}(a) (target is D_k = W_k xor W_{k-1}), a KNOWN full-rank mixed function. Product with operand
x1 = y1 + c1.word + A1: mixed contribution s (x) (X1 diag(A2) + X2 diag(A1) + X1.X2), X = y + c.word -> the
"pair vector" at column h is s (x) (y + c.word[:,h]): column-dependent. If c is orthogonal to all earlier fan-outs
the operand value is the known c.W_{k-1} and the model stays LINEAR in the A's (per column h:
T_h - offsets in span{s_n (x) (y_n + c_n.W[:,h])}). Count: first ~29 products get 2*(30-t) extra choice bits,
~ +870 bits slack total (N=95 slack ~ +1,300, comparable to N=96 now = +820, where greedy succeeds).
Fully general (nonlinear, word partial sums): ~ +60 bits/product -> count bound ~80 (vs 94). Needs a new
(per-column) solver + emitter. Potentially far larger than the -1 targeted here. NOT TESTED.
-> BLOCKED (checked against main NOTES 'Verifier accounting'): a loader may read word registers only where they are
   INVARIANT between the two traversal directions (same circuit runs with words = W_{k-1} and with words = W_k), i.e.
   only the carriers (bit5 xor bit6). A word combination c is invariant iff c.D_k is pure-low; restart D_k has rank 30
   with no relations, so no usable word operand. Idea dead.

- E1 greedy RESULT (tq-a, MEASURED; random toys, seeds 0..9/0..5/0..3/0..1; bound = smallest N with slack > 0):
  (8,4,20) bound 13: greedy 14 x9, 15 x1 | (10,4,24) bound 16: 17 x2, 18 x8 | (12,5,40) bound 26: 26 x6 |
  (16,5,52) bound 34: 35 x4 | (20,6,90) bound 53: 54 x2.  => on toys greedy = bound or bound+1.
  Planted (Np below bound): (8,4,20) Np=11 -> 11,11,11,12,12; Np=12 -> 11,13,13,14,14; (10,4,24) Np=14 -> 14,14,15,16;
  Np=15 -> 15,15,17,17; (12,5,40) Np=23 -> 25,25,26; Np=24 -> 26 x3; (16,5,52) Np=32/33 -> 35 x4.
  => greedy finds planted solutions only on the smallest toys; from (12,5,40) up it lands at the generic N.
- "Rarity" view (Poisson; lambda = #planes * 2^e * 2^-2m products in a random W): greedy's W at its failing N needs
  ~100-220 bits of rarity on toys ((16,5,52) N=34: 221 bits, failed; (20,6,90) N=53: 156, failed). k1: greedy's m=20 W
  (60 products) = 185 bits; N=95 needs 356 bits (95 products, lambda 2.6). Greedy reach ~150-200 bits; gap ~170 bits.
- Hybrid linear completion on k1 (hybrid.py, MEASURED): fix 96-f products of s5 greedy solution (s5/kg/out_a/res_1_0.pkl),
  project out, enumerate products in the KNOWN Phi' = ann(Vfix + C) (m=18): f=10 and f=40 both recovered (144 cands,
  cov 151, < 1 s). => milestone 2 (k1 N=96 reproduction) holds for the linear part; N=96 itself = s5 greedy (all 5 loaders).
- Guess-and-determine estimate (N=95): W fixed by ~20 guessed products (40 linear eqs on X each); P(20 random products
  all from one 95-solution) = 2^420 * 95!/75! / 2^(41.38*20) = 2^-279 -> ~2^279 linear solves. Fixing k products from a
  greedy run keeps solutions only for k <~ 12 (2^(423-34.8k)).
- Groebner/XL (dreg.py, semi-regular estimate, MEASURED by formula): trilinear (X,s,y) k1 N=95 with 400 vars fixed:
  n 4560, m 3800, Dreg 776, ~2^5990; planes guessed (2^170 guesses) bilinear (X,s): n 3630, m 3800, Dreg 331, ~2^3187.
  Even the toy (8,4,20) N=13 trilinear model has Dreg 53 (~2^360). Support-Minors does not apply (see Formulation).
- Structured W checked and rejected (ESTIMATE): coordinate-block V = sum S_l (x) e_l needs every low contraction T_y* (30x151)
  to have rank <= 27: ~372 bits per functional. Low-rank Phi reduces to restating ann(V). No structure found.

### Session 6 STATUS at pause (2026-11-25, paused by coordinator for the goodpjw2008 dead-word lead)
Milestone 1: method = KS-style W modelling (high factors eliminated) + exact coverage Z in CryptoMiniSat (XOR Gauss), with
hybrid guess-and-determine; greedy toy test done (above); SAT toy test tq-b still running at pause.
Milestone 2: k1 N=96 reproduced (s5 greedy + linear completion check). Milestone 3: N=95 judged OUT OF REACH (estimates above:
algebraic 2^3000+, guess-and-determine 2^279, greedy power ~185 of 356 bits needed). Nothing staged (best_alg/ not created).

## NEXT STEP
1. Fetch tq-b: `cd work/loader_attack/s6 && ../../../.venv/bin/kaggle kernels output sajid0559/gfs6-tq-b -p kg/out_tq-b`,
   summarize res.jsonl (res True + valid => SAT found N; compare phi True/False and with greedy 14 / bound 13 on (8,4,20)).
   If SAT reaches 13 on (8,4,20) or 16 on (10,4,24), run the next toy size (12,5,40) N=25? (slack -2) / (16,5,52) N=34 to see
   the time scaling; if it does not, Session 6 verdict = closed.
2. Only if reopened with a new idea: a heuristic must add ~170 bits of rarity over the voting greedy at m=20 on k1.
