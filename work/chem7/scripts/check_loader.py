"""chem7: drop-in check of replacement ANGLE_k loaders against the submitted family.

  bin/kmpy check_loader.py K=path.kmx [K=path.kmx ...] [--shots 1]

Builds the 15-circuit family from work/tb_bundle/final/dfthcsos (ThemBones' loaders, byte-identical), replaces the
given k, runs the official recover_words_from_circuits (register contract, clean workspace, phase, reverse pass) and
compares the recovered words with the base family's words and the decoded metrics (official evaluate_words).
"""
import sys, os, time
import numpy as np
ROOT = "/home/sajid/Work/google_quantum_ai"
sys.path[:0] = [f"{ROOT}/data/verifiers", f"{ROOT}/data/kickmix"]
import kickmix as km
from dfthcsos import verify as V
from dfthcsos.scoreinfra.circuits import recover_words_from_circuits
BASE = os.environ.get("BASE", f"{ROOT}/work/tb_bundle/final/dfthcsos")
args = [a for a in sys.argv[1:] if "=" in a]
shots = int(sys.argv[sys.argv.index("--shots") + 1]) if "--shots" in sys.argv else 1
rep = {int(a.split("=")[0]): a.split("=", 1)[1] for a in args}
fam = [km.Circuit.from_file(rep.get(k, f"{BASE}/angle_k_{k}.kmb")) for k in range(15)]
base = [km.Circuit.from_file(f"{BASE}/angle_k_{k}.kmb") for k in range(15)]
def tof(c): return int(c.operation_statistics().num_toffoli_like)
for k in sorted(rep):
    print(f"k{k}: toffoli-like {tof(base[k])} -> {tof(fam[k])}, qubits {base[k].num_qubits} -> {fam[k].num_qubits}")
inp = V.load_inputs(f"{BASE}/submission.npz")
edges = np.load(f"{BASE}/submission.npz")["tree_edges"]
t = time.time()
w0, lay0, t0 = recover_words_from_circuits(base, num_vectors=inp.num_vectors, num_angles=75, shots_per_address=shots, seed=1)
w1, lay1, t1 = recover_words_from_circuits(fam, num_vectors=inp.num_vectors, num_angles=75, shots_per_address=shots, seed=1)
print(f"recovered ({time.time()-t:.0f} s); toffoli per pass {t0/2:.1f} -> {t1/2:.1f}; words differ at {(w0 != w1).sum()} cells")
m0 = V.evaluate_words(inp, w0, edges, 7); m1 = V.evaluate_words(inp, w1, edges, 7)
same = all(abs(m0[x] - m1[x]) <= 1e-12 * max(1, abs(m0[x])) for x in ("error_1", "error_2", "Lambda", "E_gap", "lambda_eff"))
print("metrics identical:", same, {x: m1[x] for x in ("error_1", "error_2", "lambda_eff")})
print("PASS" if same and t1 <= t0 else "FAIL")
