# lam_search NOTES (resumable)
Goal: lower lambda_eff than 46.917982088 at fixed words/loaders. Sandbox only.

## Findings (verified by local model unless noted)
- Exact gauge: w_r -> w_r O, W_r -> O^T W_r (O in O(46)) leaves e1,e2,gap invariant; only Lam2 = .25 sum_c ||[w_r;wB_r][:,c]||_1^2 changes.
  Pairwise Givens global scan (gauge.py, 2000 angles, all 9x1035 pairs): NO improvement (best = 0 to 1e-15).
- sum_c s_c^2 vs entrywise-L1 of Gram G~_r=M_r M_r^T (lower bound of any factorization at fixed Gram): ratios 1.0000-1.0009;
  total slack 0.0766 in Lambda = 0.0136% of lambda_eff max even if bound were attainable (gold needs 0.03%).
  => columns are (nearly) sign-balanced: w_rbc ~ sigma_rb tau_rc |w|. Basins = sign vectors sigma_r.
- 21.8% of w exactly zero; all 46 columns used in every group (min sv 0.05) -> rank cap binding.

- KKT at v10 point (kkt.py): y=[0.1816, 5.8585, 5.4831] for g=[e1^2/T^2-1, e2^2/T^2-1, GIN-gap]; all 3 active.
  dlam/dT_e2 = -586 per Ha (0.586 per mHa!), dlam/dT_e1 = -18 per Ha, dlam/dgap = 5.48. Gold (-0.013) == 0.022 mHa of e2 fit.
- min e2 alone over w from current point (mine2.py, 300 LBFGS its, not fully converged): 19.8625 mHa (Lam +2.1, e1 23.9 mHa);
  distance to current w 0.035 vs ||w|| 4.77. => feasible set is a thin shell (<1% of ||w||, mod gauge) around this e2 basin.
- S, beta_1 (Hsym_lower, H1_I) are ignored by the verifier (fixed shifts) -> no lever there.
- fast.py: Gram-form model (K=(UU^T)^2 1143x1143), e2 accurate to ~4e-13 Ha, fwd+bwd 0.07s under load (machine load avg 25).

NEXT STEP: gauge multistart (gjac.py) on O(46) per group; then AL refit with fast model from perturbed starts / homotopy.
- gjac.py gauge multistart (r=8): Haar start -> 140.7 (cur 113.13), eps=0.1 -> 125.3, eps=0.02 -> 113.69 after 30 sweeps: all WORSE. Current gauge is special (sign-balanced). Gauge multistart: negative.
- al.py e0 (fast AL from v10 point, warm KKT multipliers): L-BFGS-B stops after 2 its; est feasible lambda 46.9179820844 (-4e-9). Point is locally optimal to optimizer precision.
NEXT STEP: lb.py = gauge-free relaxed problem (Lam2 -> 0.25*sum|G~_ij| lower bound) to bound what any gauge basin of this fit can reach.
- Local machine load avg 50-60 (other jobs) -> local runs unusable; moved to Kaggle GPU. kaggle/lam_ms/ (dataset sajid0559/qcc-lam-data = fast_cache.npz + lamlib.py; kernel sajid0559/qcc-lam-ms, private).
  Run 1: job A = e2-only min from 8 starts (base/perturbed/random) -> are there other e2 basins < 20 mHa?; job B = refit from e2-min point + gauge-free LB relaxation (eps 1e-7).
- lb.py local start value: relaxed f=46.91128 at current point (= -0.0143% incl. smoothing), optimisation pending.
NEXT STEP: `kaggle kernels status sajid0559/qcc-lam-ms`; `kaggle kernels output sajid0559/qcc-lam-ms -p work/lam_search/k1`; read log RESULT lines.
- GPU quota exhausted (30h/week) -> both kernels run as Kaggle CPU notebooks (private): sajid0559/qcc-lam-ms (run 1: e2 basin survey + refit-from-e2min + LB),
  sajid0559/qcc-lam-ms2 (run 2: perturb-and-refit, 8 starts: mul noise .03/.1/.3, add noise .03/.1, gauge-mix .05/.2). Pushed ~02:35 IST Nov 23; ~100 min each.
- STRUCTURE (verified numerically on v10 table): after per-column sign normalisation, ALL w entries are >= 0 except 186 tiny ones (neg mass 0.06 of 637)
  and all wB < 0. Hence |W_rc| = sum_b|w| + |wB| exactly (W = wB - sum w), Lam2 = 1/4 sum W_rc^2, wB is a free slack (never zero), and the L1 term acts only as a
  penalty (slope |W_c| per unit) on NEGATIVE weights: X_rc = sum_b w_bc u_b u_b^T is kept (almost) inside the cone of the projectors. 21.8% of w sit at 0 (active w>=0).
  On the gap-active manifold: Lambda = const + sum of positive eigenvalues of h1'.
  => Not a sign-pattern combinatorial problem; "basins" can only be distinct low-rank (46/group) fits of the two-body tensor (Burer-Monteiro local minima).
- lb.py local (eps 1e-7): after 500 its relaxed est 46.9074 and still falling -> entrywise-L1 relaxation is loose, not a useful certificate.
- KEY (02:50): e2-only landscape is extremely ill-conditioned: L-BFGS 300 its -> 19.8625, 1000 its -> 19.8369, Newton-CG (ncg.py, autograd HVP) 18 steps -> 19.8347 mHa and still creeping.
  L-BFGS refits are therefore NOT converged in soft directions; fast.py e2 cancellation noise (~1e-9 in AL) also made al.py stop after 2 its.
  local refit from e2-min point with L-BFGS: 47.065 after 600 its (slow) -> L-BFGS cannot discriminate basins at 0.03%.
  => Plan: high-precision recentred e2 (fast2.py) + projected Newton-CG on the AL (alncg.py) starting from the v10 point. A real gain may hide in soft directions.
NEXT STEP: run alncg.py from v10 point; if est-feasible lambda drops, restore with exact model (opt.restore) + write_sub + official verify.
- fast2.py (recentred e2, matches exact model to 1e-15 rel) + alncg.py (AL projected Newton-CG) from v10 point: est feasible lambda stays 46.9179820836
  (-5e-9) over 15 Newton steps (CG 100). => v10 point is a genuine KKT point, also along soft directions (verified, fast2 model). No local gain.
- (03:20) Projected Newton-CG variants (ncg.py/pncg.py/alp.py) chatter on the active set (tiny alphas); Kronecker GN preconditioner K^-1 x S^-1 is useless
  because e1 curvature (one-body) dominates stiffness. 0.1% multiplicative perturbation costs ~+0.03 in Phi and neither L-BFGS nor these get back <1e-3 quickly.
- longcg.py (3000 plain CG its on AL Hessian at v10 point): quadratic-model decrease keeps growing (-1.2e-5 at 3000, |d| 1.3e-2, residual not falling)
  => there ARE soft descent directions on the current face; but clamped full step raises Phi (bounds + stiff modes). Needs a trust-region active-set Newton (trn.py).
NEXT STEP: trn.py (Steihaug TR Newton-CG on the face, clamp trial, rho test) from v10 point; watch est=f+y.g.
- (03:35) trn.py (TR Newton-CG, clamp) from v10: est 46.9179820853 -> 46.9179820742 in 60 its (radius collapses to 1e-7 from clamping) -- real but tiny steps.
- longcg 10k its: face-quadratic model decrease -1.0e-4 and accelerating, |d| 0.17: model is ~unbounded along soft directions; the slide is stopped only by w>=0 bounds.
  Complementarity measures at v10 point: sum_{rg>0} rg*x = 0.042, sum|rg|x = 0.085, |rg|_2 on positive vars 0.036 (max 1.3e-3).
  => LP-like degenerate endgame: 6.5k positive weights are < 1e-3; true local optimum is probably much sparser. L-BFGS-B / careful step never resolved this.
  Potential gain unknown (between 1e-8 and ~1e-2). Tool being built: ipm.py = primal-dual interior-point Newton-CG on the AL in split variables.
NEXT STEP: run ipm.py from v10 point; watch Phi(x_mu) vs Phi0=46.9179820853 as mu decreases; if lower -> restore with exact model, write_sub, official verify.
- (03:30) lb2.py = L-BFGS-B on AL with fast2 (high-precision) model: unlike al.py it keeps descending: 300 its -> Phi 46.9179819996 (-8.6e-8). Slow LP-like endgame.
  Pushed sajid0559/qcc-lam-ms3 (private, CPU, up to 10 h): two long lb2 runs from v10 (LA: mu 1e4 maxcor 50; LB: mu 1e5 maxcor 120), states saved to runs/L{A,B}_state.npz each 2000 its.
  Local copy running as runs/L0 (slow, machine loaded).
NEXT STEP: poll ms/ms2/ms3 (kaggle kernels status / output -p work/lam_search/k{1,2,3}); if ms3 est drops materially below 46.917982, take runs/L?_state.npz ->
  exact restore (opt.restore analogue with model.Model on v10 src) -> write_sub -> official verify both salts -> best/.
- (03:45) local L0 (lb2): est 46.9179820853 -> ...819994 -> ...819563 -> ...819373 then L-BFGS-B stops (rel-reduction floor). Gains decay geometrically => local endgame worth ~1.5e-7 only.
  finalize.py (exact-model GN restore) on that state: f=46.917982024889 feasible (g=-5e-10,-5e-10,-2.7e-12) -> a strict but negligible gain (-6.3e-8). Pipeline works.
- atom.py: second-order value of ADDING a 47th column at the KKT point: cone-min curvature -2.4..-4.2 in every group (min eig -16..-21, ~76 negative eigs).
  => rank cap C=46 is strongly binding (so no convex-certificate of global optimality). C is read from the npz shape: official heuristic_costs(76,9,127,C,7) Toffoli:
  C=44 6341, 45 6422, 46 6500, 47 6580, 48 6658 (qubits 370 for all) -> +0.605% T per extra column > max possible lambda gain (floor 46.787 = -0.28%). C change is dead (computed with official cost fn).
NEXT STEP: als.py = exact block-coordinate (eigendecomposition) e2-only fits from random starts: is the rank-46 e2 basin unique? (cheap, decisive for "other basins")

## Session 3 (new agent, from 03:45 Nov 23)
- Local L0 (lb2) is finished (not running): last est 46.9179818995 (chunk 8, total -1.86e-7 vs v10). runs/L0_state.npz.
- k1 (ms) COMPLETE: e2-only min from 8 starts (add-noise 0..1.0 sd, 3 fully random) ALL -> 19.8306..19.8309 mHa (dist to w0 0.14..6.8).
  => single e2 value basin (up to gauge/factorisation); no other e2 basin. Refit-from-e2min: 47.0867 (unconverged). LB relax: loose, NaN later. Nothing usable.
- VERIFIED (fdtest): AD Hessian along longcg d_100 matches finite differences (dHd 3.395e-7 both) -> model/HVP correct.
- KEY (artifact.py): the "face-quadratic model decrease growing along soft directions" is a SPLIT-VARIABLE ARTIFACT: along longcg d_300..d_10000
  the unclamped AL decreases only because some wp/wn go NEGATIVE (wabs=wp+wn < |w| = fake Lambda reduction). Honest evaluation (repack -> proper |w|,
  sign changes allowed) INCREASES at every alpha (e.g. d_300 a=1e-3: unclamped -9.8e-10, honest +3.0e-8; d_10000 a=1e-3: -2.1e-7 vs +2.6e-5).
  => there is no soft descent valley; the 'potential up to 1e-2' hypothesis is refuted.
- zerotest (L0 state, LS multipliers): positive vars x<tau with rg>0: first-order value of zeroing them all = 4e-10 (tau 1e-6, 113 vars), 2e-8 (1e-5),
  1.2e-6 (1e-4, 490 vars), 9.7e-5 (1e-3, 3454 vars); actual cost of zeroing is enormous (tau 1e-5: dest +1.1e-5; 1e-4: +1.4e-2) because of stiffness
  (gap/e2 move by 1e-5..1e-2). => sparsification has first-order value < 1e-6 for weights < 1e-4. Complementarity 0.042 sits in stiff directions on large weights.
- gpcg.py (More-Toraldo bound-constrained QP on the local AL model, L0 state): q decreases ~1.8e-12 per HVP, every CG phase is cut by a bound hit
  (q=-4.6e-9 after 1270 HVPs). LP-like crawl, consistent with L-BFGS-B.
NEXT STEP: finalize runs/L0_state.npz (finalize.py) -> write_sub -> official verify (both salts) -> stage best/; wait for ms2 (k2) and ms3 (k3, ~13:30 IST).
- NOTE: local L0 lb2 was STILL RUNNING (pid 148389, 60x300 its, ~700% CPU) -- `ps aux | grep lb2` before launching anything. Chunk 53 est 46.9179817912.
- gpcg Q0 final: 4000 HVPs, q=-8.6e-9, true dPhi -8.57e-9 (model exact at |d|=1.6e-6). Too slow; abandoned.
- VERIFIED IMPROVEMENT staged: best/L0b/ (L0 state at chunk 8 -> finalize.py exact restore -> write_sub) official verify PASS both salts
  (default + alt-salt-1): lambda_eff 46.91798184218749 (-2.46e-7 vs 46.917982088), score 251,089,555.885 (-1.31), T 13214, Q 405,
  e1/e2 0.019999999995, E_gap 3.9148980000027. Files: best/L0b/dfthcsos/ (15 loaders + npz), verify_default.json, verify_alt-salt-1.json.
NEXT STEP: when L0 finishes, finalize runs/L0_state.npz again (tag L0c) -> verify -> best/L0c if lower; ms3 (k3) ETA ~13:30 IST.
- (10:55) L0 local FINISHED (60 chunks): est 46.9179817303; finalize -> 46.917981739769 (runs/L0f_final.npz).
- k2 (ms2 perturb-and-refit) COMPLETE (log k2/qcc-lam-ms2.log). k3 (ms3) COMPLETE: runs copied to runs/k3LA_state.npz, runs/k3LB_state.npz.
  LA (mu1e4, maxcor50): 153,794 its in 14,009 s: est d vs v10 = -4.4e-7 @2k, -1.0e-6 @10k, -2.2e-6 @50k, -3.4e-6 @114k, -4.5e-6 @154k
  => ~2.2e-11 per it, slowly decaying (needs >4.5M its ~ >110 CPU-h for 1e-4 even at constant rate). LB (mu1e5) stalled at -4.1e-7 after 26k its.
  finalize(LA) -> 46.917979255290 (GN restore loses ~1.6e-6 vs est because LA had e2 slack -2.2e-6).
  VERIFIED: best/LAf/ default salt PASS lambda_eff 46.917979255289744, score 251,089,542.041 (alt salt running).
  Running: lb2 P1 from k3LA_state (MU=1e5, 8x300) to close the constraint slack before finalize.
- k2 (ms2) perturb-and-refit, 8 starts: all WORSE (best 47.243 mul0.03, 47.369 add0.03; others 47.9..6e4). No other basin found.
- (11:30) P1 (lb2 MU=1e5 from k3LA, 3 chunks) closed the e2 slack (g2 -2.2e-6 -> 1.2e-7); stopped at chunk 3 (stalled). finalize -> 46.917977742260.
  VERIFIED BEST: best/P1f/ official PASS both salts: lambda_eff 46.91797774226006, score 251,089,533.944 (T 13214, Q 405, e1/e2 0.02-5e-12, gap +2.7e-12).
  vs L0b (in staged v12, 46.91798184219): -4.10e-6 lambda, -21.94 score. vs v10: -4.35e-6.
## CONCLUSION (session 3): FLATTENING. Endgame cannot reach >=1e-4 in lambda by local polishing.
  - LA rate ~2e-11/it and decaying; 1e-4 would need >4.5M its (>110 CPU-h) even at constant rate.
  - soft-valley evidence was a split-variable artifact; sparsification first-order value <1e-6 (weights <1e-4), <1e-4 even for all weights <1e-3, with huge stiffness costs.
  - e2 basin unique (8 starts incl. random), perturb-and-refit all worse, gauge/C changes dead (earlier). Stop this line.
- LAf alt-salt-1 also PASS (46.917979255289744).
- P1 (lb2 MU=1e5 from k3LA, 3 chunks, then L-BFGS-B stall): est 46.9179777325, g ~1e-7. finalize -> 46.917977742260.
  VERIFIED BEST: best/P1s/ both salts PASS: lambda_eff 46.91797774226006 (-4.346e-6 vs 46.917982088; -4.100e-6 vs L0b/v12 46.91798184219),
  score 251,089,533.944 (-23.26 vs v10, -21.94 vs L0b). e1/e2 margins 5e-12, gap 2.7e-12, pairing unchanged, T 13214 / Q 405.
- VERDICT (final): endgame is FLATTENING. 154k L-BFGS-B its on Kaggle gave -4.5e-6 total at ~2e-11/it and slowing; >=1e-4 would need >4.5M its
  (>110 CPU-h) even at constant rate. The soft-valley evidence was a split-variable artifact; sparsification has first-order value <1e-6
  (weights<1e-4) / <1e-4 (weights<1e-3); single e2 basin; perturb-refits worse. No further work recommended on this lever. No processes running.
