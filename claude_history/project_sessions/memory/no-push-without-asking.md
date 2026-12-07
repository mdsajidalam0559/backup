---
name: no-push-without-asking
description: Kaggle push rules. Private compute OK; since 2026-11-28 verified competition builds are auto-submitted (standing OK); anything public still needs approval.
metadata:
  node_type: memory
  type: feedback
  originSessionId: 34294d58-0a55-4c10-a2d8-6a86e66aa0bd
  modified: 2026-11-13T11:14:42.790Z
---

**Allowed without asking** (user said "use kaggle, lets speed up the process" on 2026-11-13): pushing and running PRIVATE, compute-only Kaggle notebooks (GPU or CPU) and private datasets for experiments. Always set `"is_private": true` and check it after each push.

**STANDING SUBMISSION APPROVAL (2026-11-28 15:40 IST):** the user said, verbatim, "as soon as you have a new built submit it, dont
wait for my confirmation". So submit each new build right away, without asking, when ALL of these hold: official verifiers
PASS on both salts for every changed file; it beats the current best (higher predicted LB); the zip round-trips (18 files) and
the signature scan is clean; the message is neutral ("vNN"). Report the ref and score afterwards. Keep within the daily limit,
and don't spend submissions on lottery rerolls without a reason. This replaces the old per-submission rule below for
competition submissions only.

**Still requires explicit approval each time:**
- anything public (notebooks, datasets, discussion posts)
- git pushes

**Why:** the user's original rule was "just dont push anything ask me first". They later relaxed it for private compute because they want speed. They also asked whether other participants could see private notebooks, so visibility is the concern.

**How to apply:** use Kaggle compute freely for training sweeps and big verifications, but never publish or submit without a fresh yes. Related: [[quantum-competition-context]].

- 2026-11-20: the user approved submitting **once** a verified own gain on top of the ThemBones base passes the
  official verifiers on two salts. Conditions: be careful, and leave no hint anywhere (submission message, file tags,
  metadata) that Claude or any AI assistant made or submitted it. Use a neutral message like "v1", and scan the files
  for strings such as claude/anthropic/opus/fable before uploading. This approval covers that one submission, not later
  ones.
- 2026-11-20: the user also approved submission v2 (chemistry refit + invsqrt −1 Toffoli cut, `work/tb_bundle/submission_v2.zip`), to go once the official invsqrt verify on both salts passes. Same no-AI-trace conditions.
- 2026-11-21: the user approved submission v3: the Almond Labs set (DQI and chemistry byte-identical, or our verified chemistry refit of it) + our invsqrt cut stacked on their invsqrt (`work/stack/`), once officially verified on both salts. Clean, no Claude signature.
- 2026-11-21: the user pre-approved the NEXT submission (v4): v3 + any verified chemistry loader wins from the chem7 agent (`work/chem7/almond_plus/`), once the full official chemistry verifier passes on both salts and the total cost is below v3's. Clean, no Claude signature.
- 2026-11-21: the user approved submission v4: the 33.10186 public base (pub33102; invsqrt and DQI byte-identical) + our chemistry refit (`work/tbchem_p33/d1e10/`, only W/H2_I changed), once the full official chemistry verifier passes on both salts with positive margins and a cost below 252,534,924.82. Clean, no Claude signature.
- 2026-11-21: the user approved submission v5 (pub33135 base + our careful-step chemistry refit, `work/v5/up/submission.zip`). Clean, no Claude signature.
- 2026-11-22: the user approved submission v6 (Leotang table + careful step, invsqrt reroll:b, `work/v6/up/submission.zip`, ref 58686676). Clean, no Claude signature.
- 2026-11-22: the user approved submission v7 (ozertuu 3,372 loaders + our tight refit, invsqrt reroll:b, `work/v7/up/submission.zip`, ref 58688462). Clean, no Claude signature.
- 2026-11-22: the user approved submission v8 (Mizero table + careful step on ozertuu loaders, invsqrt reroll:b, `work/v8/up/submission.zip`, ref 58710805). Clean, no Claude signature.
- 2026-11-22: the user approved submission v9 (Leotang new invsqrt bb676b95 + Leotang table with careful step, `work/v9/up/submission.zip`, ref 58713349). Clean, no Claude signature.
- 2026-11-22: the user approved submission v10 (goodpjw 3,357 loaders + careful-step table, invsqrt bb676b95, `work/v10/up/submission.zip`, ref 58729385). Clean, no Claude signature.
- 2026-11-23: the user approved submission v11 (v10 + DQI e368 edit + r0134 reroll, officially verified on Kaggle, `work/v11/up/submission.zip`, ref 58740015). Clean, no Claude signature.
- 2026-11-23: the user approved submission v12 ("ok submit"): goodpjw DQI 6f78ecdd + chem table LAf (verified) + invsqrt bb67, `work/v12/up/submission.zip`, ref 58761994. Clean, no Claude signature.
- 2026-11-23: the user approved submission v13 ("submit v13"): ozertuu DQI 862ae48f (public-draw lottery) + chem P1f + invsqrt bb67, `work/v13/up/submission.zip`, ref 58779436. Clean, no Claude signature.
- 2026-11-25: the user approved submission v14 ("yes submit"): 3,333 loaders + our refit npz 909595e9 + DQI 6f78 + invsqrt bb67, `work/v14/up/submission.zip`, ref 58873833. Clean, no Claude signature.
- 2026-11-25: the user approved submission v15 ("submit v15"): v14 loaders + our refit of zhuangbility table + invsqrt 6b59 + DQI 6f78, `work/v15/up/submission.zip`, ref 58878257. Clean, no Claude signature.
- 2026-11-25: user said "do whatever is required, i want a better rank" → submitted DQI reroll lottery tickets v16 (r1) and v17 (r2) on v15 base (`work/v16`, `work/v17`). Clean, neutral tags only.
- 2026-11-25: the user approved submission v18 ("submit"): 3,315 loaders + our refit + DQI 6f78 + invsqrt 6b59, `work/v18/up/submission.zip`. A broad "do whatever is required" was NOT accepted by the permission classifier as approval — always get an explicit per-submission OK.
- 2026-11-26: the user approved submission v19 ("submit v19"): 3,306 loaders + our refit + DQI b183c793 + invsqrt 6b59, `work/v19/up/submission.zip`. Clean, no Claude signature.
- 2026-11-27: the user approved submission v22 ("submit v22"): goodpjw 3,304 loaders (T 13,108) + our refit + DQI b183c793 + maoxin invsqrt 75e43352, `work/v22/up/submission.zip`, ref 59000294, scored 33.28874 (rank 58). Clean, no Claude signature. (v20/v21 were staged but superseded, never submitted.)
- 2026-11-27: the user approved submission v24 ("submit v24 expected rank?"): v23 (invsqrt b08370f2) + goodpjw v30 loaders 9-11 + our refit npz c95b2431 + DQI b183, `work/v24/up/submission.zip`, ref 59010134, scored 33.28989 (rank 48). Clean, no Claude signature. (v23 staged, superseded, never submitted.)
- 2026-11-27: the user approved submission v25 ("submit v25"): v24 + goodpjw v31 loaders 9-11 + our refit npz a343e84a + invsqrt b083 + DQI b183, `work/v25/up/submission.zip`, ref 59014597, scored 33.29000 (rank 49). Clean, no Claude signature.
- 2026-11-28: the user approved submission v26 ("submit v26"): v25 + goodpjw v32 loaders 5-7 + our refit npz 4884800a + invsqrt b083 + DQI b183, `work/v26/up/submission.zip`, ref 59017625, scored 33.29008 (rank 51). Clean, no Claude signature.
- 2026-11-28: the user approved submission v28 ("submit v28"): v27 + goodpjw v34 loaders 7-11 + our step_safe refit npz 3e2fb09b + invsqrt b083 + DQI b183, `work/v28/up/submission.zip`, ref 59048412. Clean. (v27 staged, superseded, never submitted.) The standing auto-submit approval followed right after.
- 2026-11-29 00:06 IST: v29 auto-submitted under the standing OK (goodpjw v35 loaders + our refit npz 465159e5 + maoxin invsqrt 6709af70 + DQI b183), ref 59065472. All checks passed first.
- 2026-11-29 ~01:10 IST: v30 auto-submitted (v29 + our refit of mizero's better npz, f7d81741), ref 59066792.
- 2026-11-29 ~02:45 IST: v31 auto-submitted (goodpjw v36 loaders 3-5 + our step_safe npz), ref 59069953.
- 2026-11-29 ~20:40 IST: v32 submitted (user "go ahead no permission needed"): maoxin invsqrt fb9f8e5a + DQI 6f292c66 + our refit of Atakan V3 npz, ref 59107884.
- 2026-11-29 ~20:50 IST: v33 auto-submitted (v32 + our refit of Atakan's new npz cb4ff0b9), ref 59109797.
- 2026-11-30 ~11:30 IST: v34 auto-submitted (maoxin 36-qubit invsqrt + DQI 3bfc0146 + our npz), ref 59141897, scored 33.32784, rank 64.
- 2026-11-30 ~15:30 IST: v35 auto-submitted (v34 + our refit of ozertuu npz c03cf5ca), ref 59152372, 33.32784, rank 124 (top of tie). v36 (goodpjw loaders 1-5 + refit) submitted ~16:10.
- 2026-11-30: v36 33.32786 (ref 59153438); v37 = v36 + DQI 3fb3bafb, ref 59154555, 33.32790, rank 69.
- 2026-12-01 ~11:40 IST: v38 = v37 + Elias invsqrt c04bf1d0 + our refit npz 056c80a5, ref 59191660, 33.40293, rank 62.
- 2026-12-01 ~12:20 IST: v39 = v38 + our refit of goodpjw npz 4f814bfe (c317f2b1), ref 59193173, 33.40293, rank 56.
- 2026-12-02 ~12:10 IST: v40 = goodpjw invsqrt 4c903fac + loaders 3-5 + our refit npz 818e5806, ref 59240919, 33.40544, rank 110.
- 2026-12-03 ~14:50 IST: v41 = goodpjw one-norm-kink set (r86) + our refit npz c0297dbd, ref 59295643, 33.62335, rank 118.
- 2026-12-04 ~11:40 IST: v42 = v41 + our refit of goodpjw npz 27ee56ef (be3726ef), ref 59334304, 33.62344, rank 121.
- 2026-12-06 ~16:40 IST: v43 = v42 + maoxin angle_k_11 f4c95d1e (T 12,870), ref 59437996, 33.62518, rank 167/4301 (silver).
- 2026-12-07 ~09:20 IST: v44 = v43 + DQI 0af13d33 (public-LB hold; rank was 424 vs bronze 434). Scored 33.62521, ref 59473121, rank 327/4348. Same expected private score.
