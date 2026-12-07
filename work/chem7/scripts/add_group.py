"""chem7: (R,B,C) -> (R+1,B,C) continuous DF-THC point: the new group copies the B strongest basis vectors of the
table (by sum_c w^2) with zero weights, then exact weight sweeps (ThemBones' chem_factor_als.solve_weights,
Apache-2.0) give it the best rank-C PSD block on the residual.
  QCC_DATA=... python add_group.py IN.npz OUT.npz [--sweeps 6]
"""
import os, sys
import numpy as np
sys.path.insert(0, "/home/sajid/Work/google_quantum_ai/work/chem7/tbtools")
import chem_factor_lib as L
import chem_factor_als as A
z = np.load(sys.argv[1]); U, w = np.array(z["U"]), np.array(z["W"])
R, B, C = w.shape
u = U / np.linalg.norm(U, axis=2, keepdims=True)
s = np.sum(w ** 2, axis=2).ravel()
top = np.argsort(-s)[:B]
un = np.concatenate([u, u.reshape(R * B, -1)[top][None]], 0)
wn = np.concatenate([w, np.zeros((1, B, C))], 0)
wn[R] = 1e-6 * np.random.default_rng(0).standard_normal((B, C))
refc = L.Reference()
print("before", 1e3 * refc.error2_np(un, wn), flush=True)
sw = int(sys.argv[sys.argv.index("--sweeps") + 1]) if "--sweeps" in sys.argv else 6
wn, tr = A.solve_weights(refc, un, wn, sweeps=sw, log=print)
print("after", 1e3 * refc.error2_np(un, wn))
np.savez(sys.argv[2], U=un, W=wn)
