"""chem7: recover the words each public loader family loads (official recover_words_from_circuits), per batch.
Writes fam_words.npz: for every family F, W_F (15, 1219, 5) = register after loader k, and counts T_F (15,)."""
import sys, os, hashlib
import numpy as np
ROOT = "/home/sajid/Work/google_quantum_ai"
sys.path[:0] = [f"{ROOT}/data/verifiers", f"{ROOT}/data/kickmix"]
import kickmix as km
from dfthcsos.scoreinfra.circuits import recover_words_from_circuits
E = f"{ROOT}/external"
FAM = {
    "pub33": f"{E}/pub33102/unz/dfthcsos",
    "rupam": f"{E}/ds_rupam2020_qcc-no-bodies-milestone/dfthcsos",
    "rith_d": f"{E}/ds_rithvikredrouthu_qcc-milestone-set/submission_d/dfthcsos",
    "rith_f": f"{E}/ds_rithvikredrouthu_qcc-milestone-set/submission_final/dfthcsos",
    "almond": f"{E}/almondlabs_31690/unz/dfthcsos",
    "tb": f"{E}/thembones_milestone-set/set/dfthcsos",
}
out = {}
for name, d in FAM.items():
    fam = [km.Circuit.from_file(f"{d}/angle_k_{k}.kmb") for k in range(15)]
    w, lay, t = recover_words_from_circuits(fam, num_vectors=1219, num_angles=75, shots_per_address=1, seed=1)
    cnt = np.array([int(c.operation_statistics().num_toffoli_like) for c in fam])
    hs = [hashlib.sha256(open(f"{d}/angle_k_{k}.kmb", "rb").read()).hexdigest()[:8] for k in range(15)]
    out[f"W_{name}"] = w.reshape(1219, 15, 5).transpose(1, 0, 2)
    out[f"T_{name}"] = cnt
    out[f"H_{name}"] = np.array(hs)
    print(f"{name:7s} {cnt.sum()} (recovered {t/2:.1f}) " + " ".join(f"{c}" for c in cnt), flush=True)
    print("        " + " ".join(hs))
np.savez("/home/sajid/Work/google_quantum_ai/work/chem7/chain/fam_words.npz", **out)
