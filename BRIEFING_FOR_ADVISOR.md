# Briefing: our work on the Kaggle "Google Quantum AI – Verifiable Quantum Circuit Compilation" competition

Status as of **2026-11-15, ~15:20 IST**. This is a self-contained summary for an outside advisor: what the
competition asks for, where we stand, what we tried and how much each attempt gained or lost, and what is still open.
The numbers are measured; estimates are marked as estimates.

---

## 1. The competition in brief

- **Task.** Submit three quantum circuits, in Google's `kickmix` format, that are classically verifiable:
  1. **invsqrt.** A circuit computing a phase from 1/√x. Cost = Q × (Toffoli + T/4), with rotations priced by
     their error margin.
  2. **dqi.** A decoder circuit for Decoded Quantum Interferometry: a Reed–Solomon syndrome decoder over GF(2¹²)
     (70 syndromes, 840 qubits, up to 35 errors). The public decoder works internally in the quadratic extension
     GF(4096)[t]/(t²+t+δ) ≅ GF(2²⁴). Cost = R(ε⁺) × Q² × T. R is a failure penalty with a Clopper–Pearson bound at 2⁻¹²⁸.
  3. **dfthcsos (chemistry).** Block-encoding the FeMoCo Hamiltonian (N = 76 spatial orbitals) via a DF-THC
     factorization. Cost = λ_eff × T_total × Q_total. The factorization error must satisfy error_2 ≤ 20 mHa, and
     angle circuits are capped at 128 qubits.
- **Score** = geometric mean over the three tasks of (reference cost / our cost). The sample submission scores 1.0.
- **Verification is seeded by the submission's own hash (Fiat–Shamir).** DQI failures are drawn under a secret salt,
  so DQI is the only task with randomness on the private leaderboard.
- **Dates (23:59 UTC):**
  - Mid-competition milestone prize: 2026-11-20. It needs a public notebook.
  - Longest-leader cutoff: 2027-01-04.
  - Entry and team-merger deadline: 2027-01-13.
  - Final: 2027-01-20.
- **Limits:** 5 submissions a day, 2 final picks, teams of up to 5. Winners must release code under Apache-2.0.

## 2. Leaderboard and goal

- **Leaderboard (2026-11-15, 3,059 teams):**
  - #1 scores 29.909, #20 28.035.
  - The silver line (rank 152, top 5%) is **27.31459**. The bronze line (rank 305) is 27.30661.
- **The public frontier.** Public notebooks, combined, reach **27.30683**, and 57 teams are tied there at ranks
  227–283; ties rank by submission time.
  - Silver is therefore only about +0.03% above the public plateau.
  - Plateau + 0.5% ≈ rank 63; +1% ≈ rank 37; +2% ≈ rank 27.
- **Our goal:** a top-20 finish if at all possible, otherwise at least silver.
- **Our status:** no submission yet. We will submit only once we have a real, verified gain of our own; a copy of
  public work doesn't count.

### Best public component per task (all verified locally with the official verifiers)

| Task | Component | Ratio to reference | Key numbers |
|---|---|---:|---|
| invsqrt | 46-qubit circuit (Apache-2.0 lineage) | 25.91× | Q 46, 1,511.6 Toffolis, 1 T, 33 rotations; worst error/tolerance 0.998 |
| dqi | GF(2²⁴) key-equation decoder lineage | 67.85× | Q 889, 382,600 Toffolis, 0 failures, R 1.191 |
| chemistry | coded-word DF-THC (8,143,44) | 11.34× | λ_eff 46.916, T 14,776, Q 427 |

## 3. Chemistry (our main bet)

### 3.1 How the cost works
- **Shape.** A DF-THC factorization of shape (R, B, C) has R groups. Each group has B unit vectors U_r (B × 76)
  and a weight matrix W_r (B × C).
- **The model.** With a(u) = packed vec(u uᵀ) over the 2,926 symmetric pairs, F_r = a(U_r)ᵀ W_r. The model
  Σ_r F_r F_rᵀ approximates the (pq|rs) supermatrix.
- **Angle words.** Each vector is stored as 8-bit Givens-tree angle words and loaded by "angle loader" circuits:
  QROM-like circuits, one per batch of 5 angles.
- **λ_eff is already at its floor (proof).** E_gap = base + 2·neg + ½‖W‖², with base = −559.132 fixed by the
  verifier. That gives λ_eff ≥ √(3.914898 × 559.132) = **46.787 for any submission**; the public one has 46.916. No
  gain is available from Λ, W or gauge refits: optimizing W alone (u, w fixed) converges back to the public W,
  ≤0.001%.
- **T and Q are set by the shape and the loader circuits.**
  - T breaks down as loaders 8,114 + inner prep 4,095 + Givens 2,250 + outer 317.
  - Q = 124 persistent + 303 temporary.
- **So the only real lever is a cheaper shape** that still meets 20 mHa after 8-bit rounding. Rounding adds about
  3 mHa, so we need **≈17 mHa continuous error**, as the public solution has.

### 3.2 The idea: cheaper shapes
Chemistry cost ratio if the shape is feasible (from our cost model) vs error from scratch (starter-kit Adam, 150k
epochs, Kaggle T4, **one seed each**):

| Shape | Terms R·C | Chemistry cost ratio | Error at 150k epochs (mHa) |
|---|---:|---:|---:|
| (8,143,44) public / control | 352 | 1.00 | 41.0 |
| (5,143,90) | 450 | **1.14** | **39.2** |
| (6,143,64) | 384 | **1.12** | **39.3** |
| (7,143,50) | 350 | 1.07 | 43.2 |
| (5,143,80) | 400 | 1.19 | 43.4 |
| (5,143,70) | 350 | 1.24 | 43.9 |
| (6,143,58) | 348 | 1.15 | 44.1 |
| (6,135,70) | 420 | 1.12 | 45.2 |
| (4,143,120) | 480 | 1.20 | 51.8 |

- **Value if it works:** a cheaper shape at ≤20 mHa is worth about **+4–5% overall** (≈ rank 15–30).
- **Caveat:** the claim "accuracy follows the number of terms" is contradicted by (6,135,70) and (4,143,120), and
  every row is a single seed.
- **Other constraints:**
  - Eckart–Young: at least 290 two-body terms are needed for 20 mHa.
  - B must stay in 129–143 with 8-bit angles, or the inner-prep QROAM changes and Q roughly doubles.

### 3.3 The blocker: nobody on our side reaches the deep basin from scratch

| Attempt | Result |
|---|---|
| Starter-kit Adam, 150k epochs | ~39–41 mHa |
| Localized Hamiltonian seed + full-batch fp64 L-BFGS (advisor design) | 36.8 at 14.5k evals; continued 33.68 → 32.19 → 31.41 → 31.12 → **31.03, levelled off** |
| Same method, (5,143,70) | 55.9 |
| Polish with exact weight solves (ALS) | −0.005 mHa |
| Joint L-BFGS, 26 min | −1.5 mHa |
| Matrix-free Gauss–Newton/LM, tuned (Marquardt damping, Jacobi-preconditioned CG), Kaggle | control 40.956 → 40.943; (6,143,64) 39.3 → 39.20. Damping hit its floor: a true basin floor |
| Kaggle GPU multi-start, 4 seeds × 15 min fp64 L-BFGS | control 34.7 / 35.1 / 35.3 / 35.8; (5,143,90) 46.6–47.9. **Seed spread is only ~1 mHa**; still falling at 15 min |
| Same, with "near-duplicate motif" seeding (15% of vectors as perturbed twins) | **worse** by 4–5 mHa |
| Grow-then-prune from scratch: train (8,214,44), OBS-prune to (8,143,44) | 44.2 vs plain 39.7 at equal time: worse |

**Facts about the good (public) basin:**
- 83 near-duplicate vector pairs with aligned weights; our optimizers find ~0.
- Vectors are localized; the median participation is ~2.7 orbitals.
- The diagonal (pp|qq) block holds 12.03 of ‖M‖ = 12.18.
- Each group spans ~80% of every top-K eigen-subspace, so the groups are not spectral slices.

**Precision.** All our L-BFGS code runs in float64, and a T4 does fp64 at about 1/32 of its fp32 speed, so we were
compute-starved on GPU. An fp32 mode has now been added; its speed-up is not yet measured.

### 3.4 Starting from the public solution
**One-shot conversions** from the public (8,143,44) solution into a cheaper shape, then a polish (limit 20 mHa):

| Conversion | Result |
|---|---|
| Warm start into (6,143,58) | 67 mHa |
| Warm start into (4,143,88) | 134 mHa |
| Naive compression (keep 5 groups, refit) | 663 mHa |
| "Smart" merging via shared vectors | not viable: groups share at most ~26% of weight mass |
| Truncating vectors to their top 24 orbitals | 341 mHa |
| 7-bit angles instead of 8 (progressive rounding with refits) | 142 mHa (forum: 349.7) |

**Gradual conversion (running now, local CPU, fp64, ~3 evals/s).**
- Merge public groups pairwise. This is lossless: the weights become block-diagonal, and the error stays at
  20.000. Padding the merged groups' columns (C 44 → 88–90) plus an exact weight sweep then adds capacity: 17.94
  mHa (5-group) and 18.08 mHa (6-group). The 6-group path also truncates C 88 → 64 later, which is lossy.
- Polish for 60 s, which reaches 15.47 / 15.57 mHa.
- Then remove vectors from the pooled 286-vector groups over 10 stages. Each stage uses Optimal-Brain-Surgeon
  pruning in the Gram metric with weight transfer, then exact weight sweeps, then 150 s of L-BFGS.

Error after each stage so far:

| Stage | Pooled group size | (5,143,90) after L-BFGS | (6,143,64) after L-BFGS |
|---|---|---:|---:|
| merged + polish | 286 | 15.47 | 15.57 |
| 1 | 271 | 15.46 | 15.94 |
| 2 | 256 | 16.90 | 17.84 |
| 3 | 241 | 18.46 | 20.83 |
| 4 | 227 | running | after prune 83.3, after sweeps 66.2; L-BFGS running |

- Each prune step adds 20–80 mHa at once. The error after L-BFGS is creeping up by about 1.5–3 mHa per stage, with
  7 stages to go (down to 143 per group).
- In the 6-group run, the merged groups must also shrink their C from 88 to 64.
- At this rate the runs will likely end above 20 mHa, but the stages are short (150 s). The open questions are
  whether longer stages, smaller steps or an fp32 GPU run change the slope.

### 3.5 Circuit side for a new shape: ready
- **10-bit loader compiler.** We generalized an Apache-2.0 loader planner/compiler to any table size. For 791
  addresses (the (5,143,90) table): 240 Toffolis and 99 qubits per circuit, vs 267 / 126 for 1,220 addresses.
  - Checked with an exact proof in both directions, plus a simulation following the official verifier.
  - Byte-identical regression on the public table.
- **Still missing:**
  - the first circuit (k=0) for new sizes;
  - running it on a table we trained ourselves;
  - planner quality: our planner gives 267 vs the published 263 on the public table.
- Rounding a new table must keep the "coded word" structure (affine bit codes per 16-address block) that the loaders
  exploit.

## 4. invsqrt

- The public 46-qubit circuit sits at width 46 in 391 peak windows across 5 stage families. One qubit is worth
  about 38 Toffolis.
- **Closed, all measured:**
  - **Divider rows:** 35 rows gives error/tolerance 0.949; 34 rows gives 1.34–1.36 under any truncation schedule.
  - **Divider history:** already uses the minimum (1 history bit per row in recycled wires).
  - **Rotations:**
    - a perfect error margin saves only ~0.6%;
    - the angles are already tuned (non-dyadic).
  - **Redesigns, all equal or worse:** two-pass phase, checkpointed division, tapered divisions, table reciprocal,
    root folded into the divisor, seeded quotient digits, fewer table rows.
  - **Exhaustive single-gate edit search with an exact prover:** 0 of 4,677 moves improve.
- **Open: "flag absorption".**
  - x has 21.58 bits of information, but the body carries 26 wires.
  - The 4 normalization-shift flags could be packed into slack: for k ≥ 1 the bottom 2k bits are zero; for k = 0
    the top two bits ≠ 11.
  - Freeing 1–2 qubits in all peak windows is worth +2.2–4.5% on invsqrt (≈ +0.7–1.5% overall).
  - It is a global register-allocation/pebbling problem: the flags are live in 108 of the 391 peak windows.
- **Suggested search method (strategist):** a dense static width objective from liveness data (e.g.
  Σ max(0, width − 45)), searched with annealing, beam search or ILP, calling the prover only on hits. Not RL/MCTS.

## 5. DQI

- **Structure:**
  - forward key-equation solver ~156k Toffolis;
  - per-position Chien/Forney loop ~55k (4,095 positions);
  - reverse solver ~173k;
  - Q = 840 mandatory syndrome qubits + 49 scratch.
  - GF(2²⁴) multiplication uses a rank-99 bilinear scheme (GF(16)⁶, 11 evaluation points × rank 9).
- **Closed:**
  - **Rare-gate pruning:** 0.17% of gates never fire; 84% fire on 10–50% of shots.
  - **Width shaving:** ≥880 qubits on 18% of the stream, in 685 windows.
  - **Syndrome reconstruction instead of the reverse pass:** ~137k vs 173k at best, with no register room.
  - **Generic-case-only solver:** degenerate steps occur on ~0.85% of shots, costing about +43% in R.
  - **Lower multiplier rank via flip-graph search:** ~64e9 steps, stays at 99.
- **Reverse-pass asymmetry:** +4.5k HMR and +2.9k CCZ vs forward. It looks like a deliberate qubit trade (~860
  Toffolis per qubit); not fully audited.
- **Risk:** one decoding failure under the secret salt costs about −0.15% overall, far more than the silver margin.
  Any DQI edit needs a per-shot failure rate below ~1e-7 (about 10M simulated shots).
- **Real remaining lever (strategist's view):** fewer GF multiplications per decoder stage, i.e. an
  algorithm/literature change rather than a better multiplier.

## 6. Ideas assessed but not pursued

- **Reinforcement learning:**
  - AlphaTensor-style search for the multiplier rank: too expensive, and flip graphs are the state of the art at
    this size.
  - RL for chemistry pruning decisions: each reward costs minutes, so curvature-based pruning was used instead.
  - AlphaDev-style MCTS for invsqrt: sparse reward; dense proxies plus annealing or ILP judged better.
  - AlphaEvolve-style LLM-proposed generator edits with an exact evaluator: a good fit but token-heavy.
- **"New mathematics"** (ETH-style complexity results, novel optimizers): no direct lever found. The bottleneck is
  numerical optimization in a hard nonconvex landscape, plus circuit-level register allocation.
- **Quick probes not yet run:**
  - chemistry C 44→43 with words frozen (+0.18% if it fits; estimated P ~5%);
  - Givens-tree choice for 7-bit angles (P ~3%);
  - J = 4 angle batching, which saves 8 qubits but changes the circuit count.

## 7. Strategy context

- **Leaders likely to publish notebooks** around 20 Nov (milestone prize) and 4 Jan (longest-leader prize). That
  would raise the plateau and the silver line, so reusable tools beat gains tied to today's public components.
- **Team merging** is parked until near the 13 Jan merger deadline.
- **Compute:**
  - Kaggle: 30 GPU h/week (T4 ×2), at most 2 concurrent GPU sessions; private notebooks only.
  - Local: 12 cores and 15 GB RAM, about half of it taken by other apps.
- **Endgame plan:** hold gains, re-base onto the final public bundle, stack all verified gains, and pick 2 finals.
- **An earlier strategist's estimates:** top-20 about 5–8%; silver about 30–35% without a merge; chemistry success
  about 8–15%.

## 8. Questions we would most value advice on

1. How do we reach a ≤17 mHa basin for a cheaper DF-THC shape, such as (5,143,90) or (6,143,64)? From scratch we
   stall at 31–47 mHa; gradual pruning from the public basin climbs ~2 mHa per stage. Better schedules, different
   shrink operators, or a different idea entirely?
2. Is there a cheaper chemistry lever we have missed, given λ_eff is at its proven floor and loaders are near their
   planner limit?
3. For invsqrt, is there a systematic way to free one qubit across all 391 width-46 windows?
4. For DQI, is there a known decoder formulation over GF(2^m) needing fewer field multiplications than an
   extended-Euclid / Berlekamp–Massey key-equation solver followed by Chien search and Forney?
5. With silver only +0.03% above the public plateau, what is the most reliable small gain to bank first?
