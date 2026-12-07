"""tscreen.py: SCREENING ONLY. Mean executed-Toffoli count per draw for many file variants, using the REDUCED circuit
(reduce.py; equal Toffoli counts to the full circuit, validated) and only the mbuc inputs (the classical bits that drive
conditioned blocks; syndromes do not affect executed counts). Seeds reproduce the official verifier's per-batch seeds.
  kmpy tscreen.py RED.kmb SHAS.tsv OUT.tsv --salt S --worker i --nworkers n [--batches 400]"""
import argparse, sys, time
import numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/data/verifiers')
import kickmix as km
from dqi import verify_submission_dqi as V
ap = argparse.ArgumentParser(); ap.add_argument('red'); ap.add_argument('shas'); ap.add_argument('out')
ap.add_argument('--salt', default=''); ap.add_argument('--worker', type=int, default=0); ap.add_argument('--nworkers', type=int, default=1)
ap.add_argument('--batches', type=int, default=400); ap.add_argument('--start', type=int, default=0)
a = ap.parse_args()
spec = V.ProblemSpecDQI.benchmark_instance(); BS = 256
c = km.Circuit.from_file(a.red)
_, mb_b, _ = V.validate_registers(c, spec); mbarr = km.array(mb_b)
wp = V.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
rows = [l.split() for l in open(a.shas) if l.strip()]
import glob, os
done = set()
for fn in glob.glob(os.path.join(os.path.dirname(a.out) or '.', os.path.basename(a.out).rsplit('_w', 1)[0] + '_w*.tsv')):
    done |= {l.split()[0] for l in open(fn) if l.strip()}
nbt = spec.num_shots // BS
for j, (lab, sha) in enumerate(rows):
    if j % a.nworkers != a.worker or lab in done: continue
    t0 = time.time()
    seeds = np.random.SeedSequence(V._initial_seed(sha, a.salt), pool_size=8).generate_state(8 * nbt, dtype=np.uint64).reshape(-1, 2, 4)
    tot = 0
    for i in range(a.start, a.batches):
        rng = np.random.default_rng(int.from_bytes(seeds[i, 0], 'little'))
        rng.choice(len(wp), size=BS, p=wp)
        mbuc = rng.integers(0, 4095, size=(BS, spec.m), endpoint=True, dtype=np.int64)
        sim = km.Simulator(batch_size=BS, debug_print=False, counting_operations=True, seed=int.from_bytes(seeds[i, 1], 'little'))
        sim.use_same_registers_as(c)
        sim.write_across_shots(mbarr, V.to_bits(mbuc, spec.degree))
        sim.do(c)
        tot += int(sim.operation_statistics().num_toffoli_like)
    with open(a.out, 'a') as f: f.write(f'{lab}\t{sha}\t{tot / ((a.batches - a.start) * BS):.6f}\t{a.start}:{a.batches}\n')
    print(lab, f'{tot / ((a.batches - a.start) * BS):.4f}', f'{time.time() - t0:.1f}s', flush=True)
