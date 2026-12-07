"""chem7: assemble a dfthcsos folder = Almond Labs' family (Apache-2.0) with replaced loaders (kmx or kmb).
The angle_words of submission.npz are set to the words the new family loads (official recover_words_from_circuits);
every other array is Almond's. Refuses if any LIVE word changes (decoded U must be identical) or any count rises.
  bin/kmpy assemble.py OUTDIR K=file [K=file ...]
"""
import os, sys, shutil
import numpy as np
ROOT = "/home/sajid/Work/google_quantum_ai"
sys.path[:0] = [f"{ROOT}/data/verifiers", f"{ROOT}/data/kickmix"]
import kickmix as km
from dfthcsos import verify as V
from dfthcsos.scoreinfra.circuits import recover_words_from_circuits
BASE = os.environ.get("BASE", f"{ROOT}/external/almondlabs_31690/unz/dfthcsos")
out = sys.argv[1]
rep = {int(a.split("=")[0]): a.split("=", 1)[1] for a in sys.argv[2:]}
os.makedirs(out, exist_ok=True)
fam, rows = [], []
for k in range(15):
    b = km.Circuit.from_file(f"{BASE}/angle_k_{k}.kmb")
    c = km.Circuit.from_file(rep[k]) if k in rep else b
    nb, nc = (int(x.operation_statistics().num_toffoli_like) for x in (b, c))
    assert nc <= nb and c.num_qubits <= 128, (k, nb, nc, c.num_qubits)
    rows.append((k, nb, nc, c.num_qubits))
    if k in rep:
        c.to_file(f"{out}/angle_k_{k}.kmb")
    else:
        shutil.copy(f"{BASE}/angle_k_{k}.kmb", f"{out}/angle_k_{k}.kmb")
    fam.append(km.Circuit.from_file(f"{out}/angle_k_{k}.kmb"))
z = dict(np.load(f"{BASE}/submission.npz"))
w, lay, t = recover_words_from_circuits(fam, num_vectors=1219, num_angles=75, shots_per_address=1, seed=1)
edges = z["tree_edges"]
inp = V.load_inputs(f"{BASE}/submission.npz")
m0 = V.evaluate_words(inp, z["angle_words"], edges, 7)
m1 = V.evaluate_words(inp, w, edges, 7)
for x in ("error_1", "error_2", "Lambda", "E_gap", "lambda_eff"):
    assert m0[x] == m1[x], (x, m0[x], m1[x])
print(f"words changed at {(w != z['angle_words']).sum()} (dead) cells; metrics bit-identical")
z["angle_words"] = w.astype(z["angle_words"].dtype)
np.savez(f"{out}/submission.npz", **z)
print("k  almond  new  qubits")
for k, nb, nc, q in rows:
    print(f"{k:2d}  {nb:6d} {nc:4d}  {q}{'  *' if nc < nb else ''}")
print(f"per pass: {sum(r[1] for r in rows)} -> {sum(r[2] for r in rows)} (recovered {t / 2:.1f})")
