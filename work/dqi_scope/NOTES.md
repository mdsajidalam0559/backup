# dqi_scope: scoping two DQI leads (Horiguchi–Koetter Forney, reverse-pass qubit trade)

Base: base.kmb (sha b183c793…, 69,782,187 ops, 900 q, ~316.1k Toffolis/shot). Op indices match tonylica's 4b572141
build to within 1 op (release has 69,782,188 ops). Started 2026-11-28. VERIFIED = measured; EST = estimate.

## Tools (all light, local, seconds)
- `runs/exec4.bin`: per-Toffoli executed counts, psim (../dqi_prune/sim/psim, PSIM_GEN=dist, 4 x 2048 shots, seed 778;
  T = 316,129.2/shot, 0 failures). 1 batch takes 2.4 s. Loader: `ex.py`.
- `stage_ranges.py` -> `runs/stage_ranges.txt`: op range of every tonylica generator stage (sum = 69,782,188 exactly).
- `stage_ops.py`: per-stage static HMR/CCX/CCZ and executed Toffolis by type.
- `runs/hmrcost_base.tsv`: ../dqi_prune/sim/hmrcost2 on base (Toffolis conditioned on HMR outcomes, per HMR).
- `freeprof.py`: exact-ANF idle-zero wire count (tb_dqi/tony/anf3.iv) at each executed Toffoli, per stage.
- `conv_count.py`, `conv_exec.py`, `part_count.py`, `kit_stages.py`: build pieces of the ThemBones kit decoder
  (external/thembones_milestone-generators/dqi/kit/kv_unfused5/playbook/kit/decoder) with bin/py313 + data/kickmix
  and count/simulate Toffolis.

## Stage table of base.kmb (VERIFIED, executed Toffolis/shot, 8192 shots)
| stage (tonylica file) | ops | exec Tof | static HMR | static CCZ |
|---|---|---|---|---|
| quantum_decoder_to_field_1 | 19.98M-32.40M | 90,687 | 12,016 | 96 |
| field 1 site (D16 products) | 32.40-32.46M | 196 | 12 | 0 |
| field_1_to_field_2 | 32.46-33.29M | 2,893 | 271 | 0 |
| field 2 site | 33.29-33.36M | 250 | 60 | 0 |
| field_2_to_root_1330 pre-scan | 33.36-37.47M | 32,750 | 3,495 | 1 |
| SCAN (same file) | 37.47-42.45M | 44,196 | 40,250 | 4,025 |
| root_1330_phase_to_field_3 | 42.45-46.88M | 23,844 | 3,310 | 201 |
| field 3 site | | 208 | 0 | 0 |
| field_3_to_field_4 | 46.90-49.96M | 14,027 | 1,561 | 301 |
| field 4 site | | 196 | 12 | 0 |
| decoder_return | 49.98-69.78M | 106,883 | 19,645 | 2,092 |
Forward (excl. scan) 126.8k, reverse 145.1k: surplus +18.3k Tof, +8.7k HMR, +2.5k executed CCZ.

## Lead 1: Horiguchi–Koetter — NO-GO
- Scan = 4,025 iterations, each exactly CCX x10 + CCZ x1 (VERIFIED pattern 'XXXXXXXXXXZ' x 4,025; 40,250 HMR
  uncomputes), 44.2k/shot. Kit source (exp/scan/scan.py) matches: per point, Chien update of A and B by constant
  scalings (CX only), zero test of B(beta) (12 literals), CCZ(flag, A(beta)[masked parity]); masks rescaled CLASSICALLY by
  c = 1/(beta P(beta)). A is "already residue-converted": A(beta)/(beta P(beta)) = error value at roots.
  => per position: 0 field multiplications, no Omega, no Lambda'. 11 Toffolis = minimum for a 12-literal AND with a
  phase target. HK per-position saving = 0 (any per-position division costs >= ~190 Tof x 4,025).
- Values ARE needed: verifier phase = (-1)^sum popcount(e_j & M_j), M_j uniform. Locations alone cannot give it.
- Solver side: the Forney division is done once polynomially ("convert": C = A/B' mod B via half-degree Bezout on the
  char-2 split B = E^2 + z O^2, B' = O^2), then a Hankel map (kit tri, 147 rank-1 products) turns Laurent coefficients
  into the numerator C. That Hankel is the only "form Omega" step HK could avoid: kit count 6,174 fwd + 6,174 rev =
  12.3k (VERIFIED part_count.py) = theoretical ceiling 3.9% of T (if HK's inputs were free).
- HK's inputs are not free: needs the auxiliary polynomial B~ (this interpolation-based decoder never forms it) and
  C = z^70 (B~ B')^{-1} mod B = a FULL-degree-35 modular product + inverse. EST: B~*O^2 mod B alone ~2,400 GF(4096)
  products x 42 Tof ~ 100k; the inverse more (kit's half-degree convert is already 68.4k fwd / 69.5k rev static,
  VERIFIED conv_exec.py). Net strongly negative.

## Lead 2: reverse-pass qubit trade — NO-GO
- Break-even now: 1 qubit = 2T/Q = 702 Tof/shot (the KB's "~860" equals 2T/Q of the older 386k/889 circuit, i.e. it
  was the exchange rate, not a measured trade ratio; no per-step derivation of "16k = 19 qubits" exists).
- HMR-conditioned fix-ups (recompute to repay a measured value's phase): 1,094/shot in total, ALL in the reverse
  (decoder_return 1,083, F3->F4 11). Biggest four are the degree flags q837 411, q78 212, q26 207, q328 205 (k-dependent;
  prune notes show their inputs are destroyed before the HMR, so holding cannot remove the recompute). Each < 702, so
  none is worth a qubit even if holding worked. Ceiling 0.35% T.
- Rest of the surplus (~17k) = rebuilding forward-retired information (forward non-scan measures ~15.9k bits; reverse
  pays ~1.2 Tof per measured bit). Holding that information instead must cross the scan, where the width is 900 on every
  iteration (840 regs + 50 idle + 10 chain; dqi_width). So every held bit is +1 Q = 702 Tof, vs ~1-few Tof saved.
- Width profile (VERIFIED freeprof.py): median ~24 idle-zero wires at executed Toffolis in every non-scan stage, but
  full-width spikes: 185 ranges in forward, 4,025+ in scan, 625 in reverse. Earlier holding studies (tb_dqi livescan,
  dqi_width) found 0 holdable spans.
- Expected recoverable: ~0. Optimistic ceiling ~0.1-0.3% T (+0.01-0.03 score) from unidentified local conversions.

## NEXT STEP
Both leads closed. If anything is pursued on DQI, the only loose thread seen here is LOCAL width slack (not the reverse
trade): kit kernels exist in Toffoli/width variants (e.g. division 324T@49 private vs 414T@25; inverse24 reverse
215T@42 vs 220T@39), and the circuit has ~24 idle wires at the median Toffoli. A kernel call whose entire lifetime avoids
full-width spikes could take the wider, cheaper variant at zero Q cost. Unscoped: needs mapping tonylica's recovered
native assembly to kit kernels (no linear correspondence found earlier, dqi_prune/cspan.py), so days of work, low odds.

## CHECKPOINT
2026-11-28: scoping complete; report delivered. Nothing built, nothing pushed to Kaggle, no submission.
