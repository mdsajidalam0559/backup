"""tharness.py: SCREENING ONLY (not the official verifier). Reproduces the official DQI verifier's per-batch seeds for a
given circuit sha256 + salt and counts executed Toffoli-like ops per batch with kickmix.Simulator (same sim seeds).
  kmpy tharness.py CIRCUIT.kmb --sha HEX [--salt S] [--batches a:b] [--inputs]   (--inputs: also write the real shots)
Prints per-batch toffoli totals and the mean over the batches run."""
import argparse, sys, time
import numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/data/verifiers')
import kickmix as km
from dqi import verify_submission_dqi as V
ap = argparse.ArgumentParser(); ap.add_argument('kmb'); ap.add_argument('--sha', required=True); ap.add_argument('--salt', default='')
ap.add_argument('--batches', default='0:400'); ap.add_argument('--inputs', action='store_true'); ap.add_argument('--quiet', action='store_true')
a = ap.parse_args()
spec = V.ProblemSpecDQI.benchmark_instance(); BS = 256
c = km.Circuit.from_file(a.kmb)
base_seed = V._initial_seed(a.sha, a.salt)
nb = spec.num_shots // BS
seeds = np.random.SeedSequence(base_seed, pool_size=8).generate_state(8 * nb, dtype=np.uint64).reshape(-1, 2, 4)
lo, hi = map(int, a.batches.split(':'))
if a.inputs:
    syn_q, mb_b, _ = V.validate_registers(c, spec)
    tables = V.FieldTables(km.GF2Field(spec.degree)); wp = V.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
tot = 0; t0 = time.time()
for i in range(lo, hi):
    sim = km.Simulator(batch_size=BS, debug_print=False, counting_operations=True, seed=int.from_bytes(seeds[i, 1], 'little'))
    sim.use_same_registers_as(c)
    if a.inputs:
        rng = np.random.default_rng(int.from_bytes(seeds[i, 0], 'little'))
        syn, mbuc, ph = V.sample_shots(spec, tables, rng, BS, wp)
        sim.write_across_shots(km.array(syn_q), V.to_bits(syn, spec.degree)); sim.write_across_shots(km.array(mb_b), V.to_bits(mbuc, spec.degree))
    sim.do(c)
    t = int(sim.operation_statistics().num_toffoli_like); tot += t
    if not a.quiet: print('batch', i, t, flush=True)
print(f'MEAN {tot / ((hi - lo) * BS):.6f} batches {lo}:{hi} time {time.time() - t0:.1f}s', flush=True)
