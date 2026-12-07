"""Write work/tbchem/submission.npz from a state file (w, H2_I) and check it with the official evaluate_words."""
import sys, json, shutil, numpy as np
from pathlib import Path
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/data/verifiers')
from dfthcsos import verify as V
from dfthcsos.scoreinfra import dfthc_math as DM
from scipy.optimize import linear_sum_assignment
SRCDIR = Path('/home/sajid/Work/google_quantum_ai/external/new_leotang09_vqcc-t7421-submission/unz/dfthcsos')
OUT = Path('/home/sajid/Work/google_quantum_ai/work/tbchem_p336')
state = sys.argv[1]; dest = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT / 'submission.npz'
st = np.load(state)
z = np.load(SRCDIR / 'submission.npz'); orig = {k: np.array(z[k]) for k in z.files}
new = dict(orig)
new['W'] = np.ascontiguousarray(st['w'], dtype=orig['W'].dtype).reshape(orig['W'].shape)
new['H2_I'] = np.ascontiguousarray(st['H2_I'], dtype=orig['H2_I'].dtype).reshape(orig['H2_I'].shape)
np.savez(dest, **{k: new[k] for k in z.files})       # same key order, uncompressed like the original
chk = np.load(dest)
assert list(chk.files) == list(z.files)
for k in z.files:
    assert chk[k].dtype == orig[k].dtype and chk[k].shape == orig[k].shape, k
    if k not in ('W', 'H2_I'):
        assert np.array_equal(chk[k], orig[k]) and chk[k].tobytes() == orig[k].tobytes(), k
inp = V.load_inputs(dest)
m = V.evaluate_words(inp, chk['angle_words'], chk['tree_edges'], 7)
# pairing check vs original
def pairing(inp):
    u = DM.reconstruct_u_vectors(orig['angle_words'] / 64, orig['tree_edges'])
    R, B, C = inp.w.shape; N = 76
    one, U2 = DM.split_u_vectors(u / np.linalg.norm(u, axis=1, keepdims=True), inp.w)
    X = DM.reconstruct_x(U2, inp.w); X = np.tril(X) + np.swapaxes(np.tril(X, k=-1), -1, -2)
    h1t = inp.ref['oei'] - 0.5 * np.einsum('prrq->pq', inp.ref['tei'])
    h = DM.build_h1_prime(h1t, inp.S, inp.beta_1, inp.ref['electrons'], inp.W, X)
    ev, phi = np.linalg.eigh(h); ov = np.abs(one @ phi)
    qi, ii = linear_sum_assignment(-ov); p = np.empty(N, int); p[qi] = ii
    srt = np.sort(ov, axis=1)
    return p, float((srt[:, -1] - srt[:, -2]).min())
p_new, sep = pairing(inp); p_old, sep0 = pairing(V.load_inputs(SRCDIR / 'submission.npz'))
print(json.dumps(m, indent=1))
print('passes_accuracy', V.passes_accuracy(m), 'pairing unchanged', bool(np.array_equal(p_new, p_old)), 'min overlap separation', sep, sep0)
print('margins: e1 %.3e e2 %.3e gap %.3e Lambda-49 %.3f' % (0.02 - m['error_1'], 0.02 - m['error_2'], m['E_gap'] - 3.914898, m['Lambda'] - 49))
print('lambda_eff rel change %.6e ; est cost %.4f' % (m['lambda_eff'] / 46.932071377926974 - 1, m['lambda_eff'] * 13436 * 405))
