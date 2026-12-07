# dqi_width/redesign: a DQI at <= 899 qubits with net gain (multi-session; deadline 2027-01-20)

Base: tonylica 4b572141 (900 q, T 316,131/shot, R 1.19126). Net gain needs (Q'/900)^2 * (T'/T) < 1:
899 -> T' <= T + ~700; 889 -> T' <= T + ~7,600. "VERIFIED" = measured; "EST" = estimate.
Previous session (one-wire eviction study, no-go at the ~700 budget): ../NOTES.md.

## Session 1 (2026-11-23)
### Sampled width profiles (wsim WPROF_OUT, 2048 shots k~U[18,35] + uniform; tony agrees with exact ANF: 4.62M vs 4.70M ops at 900)
| circuit | Q (file) | sampled max | ops at max | ops >= max-1 | mean T (wsim, 2048 shots) |
|---|---|---|---|---|---|
| tony 4b572141 | 900 | 900 | 4.62M | 4.90M | 316,140 |
| 821bf8d1 (Syed v12 lineage) | 889 | 889 | 1.56M | 7.46M | 382,600 |
| Syed portfolio 46446af1 | 890 | 889 | 1.26M | 7.36M | 368,700 |
| ThemBones file A 2c043a9a | 901 | 901 | 2.16M | 8.66M | 344,000 |
Profiles (50 bins, max live): tony is 900 almost everywhere from 20M to the end (forward, loop, reverse).
821/Syed: forward+reverse at 888-889, Chien loop plateau at 874-875 (!). Tony's loop: 840+50 idle stored+10 chain.
Files: wp_<name>.u16 (per-op live after op), profsum.py, mkhdr.py (wsim GEN header from a circuit's registers).
Cost check (EST, R equal): tony 900^2*316,131 = 2.561e11; Syed 46446af1 890^2*368,700 = 2.920e11; 821 889^2*382,600 = 3.024e11.

### The 50 loop-idle stored values (VERIFIED, ltrack3 T0=35.3M, rows_353.bin)
48 of them: quadratic forms of rank 48 in the 35.3M state (= bits of two GF(2^24) products, 24 Toffolis/bit if
both 24-bit factors are present); q54, q188: deeper (84-96 products). Factors are not recoverable at 36.135M or 42.45M.
Running: rowspan.py over dump_rev.bin (states every 50k ops 36.15M..69.8M, step 4 => every 200k): when are the
factor rows back in span (reverse-pass mirror point)? If before the value's first real use, evicting one bit
costs ~24 Toffolis (deferred Clifford phase fixup + recompute) instead of being impossible.
- (session 1 cont.) rowspan.py was too slow; replaced by rowspan2.py (vectorized; sanity: at T0 all 48/48 rows in span).
  Output rowspan2.txt: "t rank full <#values with all 48 rows in span> max <best> per-value counts".
- Stage map of tony (VERIFIED from per-region exec Toffolis, out_tony.bin + wp_tony.u16):
  0-19.99M classical/Clifford prelude (0 Toffoli, width 840); 19.99M-36.1M forward key-equation solver (~126k T);
  36.1M-42.98M Chien/Forney scan (44.2k T in the loop proper); 43M-69.6M reverse solver (~146k T). Width 900 in all three.
  821bf8d1: 11.15M-25.1M forward (888-889, floor 864), 25.1M-29.1M scan (875), 29.1M-48.3M reverse (888-889).
  Syed's floor of 864-865 = 24-25 ancillas held across almost the whole decoder.
- Simple product-cache drops (idle segment begins right after a CCX into w, both controls idle until e):
  only 10 segments, 21 ranges (cachecand.txt). Caching is not the main width consumer.
- **Loop eviction FOUND (sampled, EST cost +24 Toffolis/shot):** rowspan2.txt: at 42.90M (end of scan) all 48 factor
  rows of all 48 stored product bits are back in span (24 of them stay until ~43.1M). sim/firstread.c: the R group
  (q3,q16,q19,q46,q141,q258,q317,q517,q677,q818,q631,q752) after 36.135M sees only `Z if b` (42.4527M), then CX-into
  from ~42.889M, and is first READ at 46.70M (q3,q16,q19,q46) or 50.59M (others).
  Plan for one bit v (e.g. q631): HMR q631 -> fresh bit m right after its last touch (~36.135M); fold `Z q631 if b`
  into m ^= b; leave the CX-into ops (wire then holds sum x); at t_r in [42.89M, 42.95M] (factors present) apply
  the m-conditioned Clifford phase (-1)^{m Q} and add v back with rank(Q)/2 = 24 CCX targeting q631.
  Frees one wire over 36.135M..42.889M = all loop ranges except two at 42.9766M-42.9777M.
- Remaining 900-moments outside the loop: 872 ranges / 4.64M ops in 32 clusters (19.99M-36.1M and 43M-69.6M),
  e.g. 20.537M-21.653M is a 1.1M-op pure-CX window (1,465 Toffolis) with 48 idle wires.
- Deferred-phase eviction, LINEAR recompute (sim/lincov.c = wsim + LINCOV mode; cand_nonloop.bin = 281,731 idle
  segments covering non-loop ranges; tests v(s) in span(other wires) at the 2k-grid point before c1 (first write) and
  before r (first read); lincov_eval.py): covers only 38 of 872 non-loop ranges; 25 uncovered runs remain
  (lincov_nonloop.res.cov.npy). Uncompute is free (HMR + m-conditioned Clifford phase applied later where v is
  expressible); the cost is only the recompute: 0 if linear, rank(Q)/2 Toffolis if quadratic in present forms.
- Syed vs tony: Syed's scan holds 27 idle wires (sim/touchscan on 821, 25.3M-28.9M) vs tony's 50 => tony carries one
  extra 24-bit GF(2^24) product across the scan. Syed's whole decoder keeps a 24-25 wire floor (min width 864-865).
  The two decoders have different register layouts and multipliers, so swapping whole stages between them is not a
  circuit-level splice (stage-boundary states differ). Realistic hybrid = tony + local deferred-phase evictions.

## MILESTONE 1 (2026-11-23) - see report; estimate for 899:
- loop: evict 1 bit of the extra stored product: +24 Toffolis (EST, sampled factor availability at 42.90M).
- 25 non-loop runs: need the same quadratic test per run; if ~12-24 each and no sharing => ~300-600 (EST, unverified).
  Net factor at +624: 0.99778*1.00197 = 0.99975 (tiny gain). Needs most runs to be cheap or shared to be worth it.

## NEXT STEP
1. Exact quadratic tool for the 25 non-loop runs: for each run, the wires idle (or target-only) across it; for each,
   ltrack3 at T0 = shortly before its creation -> quadratic rows; rowspan2-style availability scan from the run end
   to the wire's first read. Cost = min rank/2 per run; check sharing across runs.
2. Prototype the loop eviction on q631 (exact ANF proof of v = Q(forms at t_r)), build, kmbsim on verifier draws.
- (session 2) Fine scan (dump_fine.bin, 1k-op grid): all 48 factor rows of every stored product bit are in span at
  42.890M..42.904M only (42.883M: 24/48 for some values; 42.905M: 0/24). R's first CX-into is 42,889,575.
- (session 2) q631 exact decomposition (q631_derive.py, bm_631.bin from ltrack3 LT_BM): v = sum_{i<=24} u_i w_i + lambda
  over the 35.3M state; sampled check Q(T0) == q631@42.0M on all 2048 shots. At 42.890M..42.904M all 48 u/w are in
  span but lambda is NOT (lamscan.py, resscan.py; also cur(q631) - quad not in span). So the 24-CCX recompute plan
  for q631 FAILS as is: the linear part of v is missing. lincov with LINCOV_CUR (target = wire's current value at the
  test point; lincov_all_cur.res over all 459k segments): no loop coverage, 36/872 non-loop ranges.
- Running: lamscan over dump_rev (when is lambda available at all?); next: same for all 48 stored bits.
- (session 2) Stored-bit loop eviction is DEAD: for q631, lambda (linear residue of v over the 35.3M state) is never in
  span of the other wires from 36.15M to 69.8M (lamscan over dump_rev, 50k grid); at 42.88-42.90M the circuit XORs the
  quadratic part into R, leaving R = lambda, which lives only in R. lam48.py: same picture for all 48 stored bits
  (the second product's bits are read already at ~42.455M, before their factors return).
- **KEY FIND: the ThemBones DQI kit is width-parameterized.** external/thembones_milestone-generators/dqi/tools/
  dqi_dq3_w901.py: "The kit chooses kernel forms by comparing the live count with a ceiling literal: 889 or 900; its
  own dispatcher (exp/next/a01/dispatch.py, called with ceiling 900 by the line's decode root) rewrites both literals
  to 900 ... e.g. flag-free 24-bit inverse: space 36 -> 183 Toffolis; space 37 -> 179." The kit also contains
  cap898 variants (exp/next/a07/log_source_cap898.py, exp/next/a13/decode_inv72_cap898.py).
  Kit = atakanaldemir/qcc-c44-five-helper-release-sources (Apache-2.0), copied to kitbuild/kit; entry
  `kmpy build.py OUT.kmb` (decode_carry_round7: "q26's decoder ... at 892 qubits"). Building the baseline now
  (kitbuild/build_base.log). Plan: rebuild at ceilings 900/899/898 and measure T vs width; then figure out which
  post-passes turn the kit build into tony's 316k file.
- **tony's own DQI source found (public, Apache-2.0 notices):** Kaggle dataset tonylica/quantum-ai-32-85306-task-generators
  v2, downloaded to external/tonylica_gen/unz/ (notebook in external/tonylica_nb/). dqi/build.py rebuilds 4b572141
  byte-exactly (README). It is NOT a parametric generator: stages.json = recovered native KMX blocks (decoder/*.kmx.xz,
  the ThemBones-derived "compact PA001" parent from submission 58622653) + generated parts: selector.py (classical
  lambda/mu gauge selector: 4,024 residuals, odd-even sort - this is the 0-19.96M classical prelude), lambda_phase
  (12x12 classical XORs into b49146..), restore_gauges, and arithmetic.py (4 "D16" product substitutions, 70- and
  84-term formulas, at field sites 1-4). "The upstream optimizer that chose the formulas was not recovered."
  Stage op counts (KMX lines): classical_decoder_entry 138,583; quantum_decoder_to_field_1 12,419,616;
  field_1_to_field_2 831,418; field_2_to_root_1330_phase 9,093,322; root_1330_phase_to_field_3 4,431,050;
  field_3_to_field_4 3,053,935; decoder_return 19,804,589; D16 field blocks ~1k-13k each.
  => approx op map: selector 0-19.96M | entry ..20.10M | q_dec_to_field1 ..32.52M | f1 | f1->f2 ..33.37M | f2 |
  f2->root1330 ..42.49M (forward tail + scan loop) | root1330->f3 ..46.92M | f3 | f3->f4 ..49.98M | f4 | return ..69.78M.
  Any width change must be made at circuit (KMX) level, but the stage split gives clean splice points.
- Kit baseline build (kitbuild/, `kmpy build.py`, 7.3 min, peak RSS 3.4 GB): Q 900, static T 457,849, 63.1M ops,
  sha 207e38fa...; wsim mean T 403,507 (2048 shots, 0 value errors). Sampled width: 900 on only 2,319 ops, >= 899 on
  9,094 ops. So the kit is far behind tony (316,131) and is not a usable base; its ceiling knob only helps the kit.

## MILESTONE 1 (redesign) CONCLUSION, 2026-11-23
- Stage map: see the op map above (tony's own stages.json) + per-region Toffolis (forward ~126k, scan 44.2k,
  reverse ~146k).
- Width: tony is 900 almost everywhere from 20M to 69.6M; Syed 821 runs 888-889 with a scan plateau at 875 (27 idle
  wires vs tony's 50, i.e. tony keeps one extra 24-bit GF(2^24) product plus a bit across the scan).
- Hybrid options, all EST:
  (a) Stage swap Syed<->tony: not a splice (different decoders/register layouts/multipliers).
  (b) Evict a stored product bit across the scan: its linear residue lambda lives only in R from 36.135M on
      (VERIFIED sampled, lamscan/lam48) -> needs re-deriving 35.0-36.1M data (thousands of Toffolis). Dead.
  (c) Per-iteration chain with 9 ancillas: +0.5 x 4,026 = ~+2,010/shot (loop alone; break-even 700). Net worse.
  (d) Non-loop: free linear evictions cover only 36/872 ranges; 22 runs left (quadratic test not done).
  => No hybrid found with net gain for 899. Best known: (c) + unknown non-loop cost, factor >= 1.004 (worse).

## NEXT STEP (only if the coordinator still wants to push)
- The only structural lever left is in the 35.0M-36.1M block (inside field_2_to_root_1330_phase, KMX lines
  ~1.6M-2.7M of that stage): rewrite it so that one of the two GF(2^24) values held across the scan is produced
  after the scan from data the scan keeps (its factors are back in span at 42.890-42.904M; the missing piece is the
  24-bit linear residue L, which would have to come from a re-derivation). Needs a full understanding of that block.
- Otherwise stop: 900 is the efficient width for this lineage.
