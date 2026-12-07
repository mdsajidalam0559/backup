"""Build a loader set for new words that differ from the base only in bit 0 (linear-rest edits).
usage: build_set.py NEW_WORDS.npy WEIGHTS_NPZ OUTDIR   (WEIGHTS_NPZ supplies W, H2_I; other arrays from base npz)"""
import sys, io, os, pickle, numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/word_descent')
from emit30 import read_loader, run_loader, word_bits, build_loader, build_window, km
from lin0 import L30, edit_R
from win0 import edit_window
BASE = '/home/sajid/Work/google_quantum_ai/work/v24/stage/dfthcsos'
FMT = {'CX': 'CX q%d q%d', 'X': 'X q%d', 'CCX': 'CCX q%d q%d q%d', 'HMR': 'HMR q%d b0', 'CZ': 'CZ q%d q%d if b0', 'Z': 'Z q%d if b0'}
newW, wsrc, out = np.load(sys.argv[1]).astype(np.int64), sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
z = np.load(BASE + '/submission.npz'); arr = {k: np.array(z[k]) for k in z.files}
oldW = arr['angle_words'].astype(np.int64)
assert ((newW ^ oldW) & ~1 == 0).all(), 'only bit-0 changes supported'
assert (newW[:, :5] == oldW[:, :5]).all(), 'batch 0 must not change'
tof = 0
for k in range(15):
    src = f'{BASE}/angle_k_{k}.kmb'; dst = f'{out}/angle_k_{k}.kmb'
    hdr, ops, sel, wq = read_loader(src)
    dold = word_bits(oldW, k) ^ word_bits(oldW, k - 1); dnew = word_bits(newW, k) ^ word_bits(newW, k - 1)
    dd = dold ^ dnew                                    # 35 x NV
    deltas = {j: dd[7 * j] for j in range(5) if dd[7 * j].any()}
    if not deltas:
        open(dst, 'wb').write(open(src, 'rb').read())
    else:
        assert k >= 1
        if isinstance(L30[k], bytes):
            b2 = edit_window(L30[k], sel, wq, word_bits(oldW, k - 1), deltas)
            new = build_window(b2, wq)
        else:
            new = build_loader(edit_R(L30[k], deltas), sel, wq)
        km.Circuit.from_file(io.BytesIO(('\n'.join(hdr + [FMT[t[0]] % t[1:] for t in new]) + '\n').encode()), format='kmx').to_file(dst, format='kmb')
    _, ops2, sel2, wq2 = read_loader(dst)
    zin = word_bits(newW, k - 1); zout = run_loader(ops2, sel2, wq2, zin)
    assert np.array_equal(zout, word_bits(newW, k)), f'loader {k} does not produce the new words'
    assert np.array_equal(run_loader(ops2, sel2, wq2, zout), zin), f'loader {k} does not undo itself'
    t_old = sum(t[0] in ('CCX', 'CCZ') for t in ops); t_new = sum(t[0] in ('CCX', 'CCZ') for t in ops2)
    assert t_old == t_new, (k, t_old, t_new)
    tof += t_new
    print(k, 'edited' if deltas else 'copied', 'slots', sorted(deltas), 'toffolis', t_new, flush=True)
print('one pass toffolis', tof)
wz = np.load(wsrc)
arr['angle_words'] = newW.astype(z['angle_words'].dtype)
arr['W'] = np.array(wz['W'], dtype=z['W'].dtype); arr['H2_I'] = np.array(wz['H2_I'], dtype=z['H2_I'].dtype)
np.savez(f'{out}/submission.npz', **{k: arr[k] for k in z.files})
print('wrote', out)
