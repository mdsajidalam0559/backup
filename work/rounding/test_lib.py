import numpy as np, time
import rlib
from rlib import N
ctx = rlib.Ctx()
mx = np.load('maoxin/state.npz')
print('maoxin codes', rlib.check_codes(mx['angle_words']))
print('public codes', rlib.check_codes(ctx.public_words))
# packed error vs official on public
st = np.load(rlib.ROOT / 'work/chem/public/state.npz')
R, B, C = st['w'].shape
U2 = st['vectors'][N:].reshape(R, B, N)
t = time.time(); e = rlib.packed_err(U2, st['w'], ctx.Ms, ctx.MM); print('packed err public', e * 1e3, time.time() - t)
m = ctx.metrics_words(ctx.public_words, ctx.public_w, ctx.W_pub); print('official public', m)
# gauge fix test on a continuous checkpoint
z = np.load(rlib.ROOT / 'work/optlab_grow/runs/trim_8_129_44/stage_grown.npz')
U = z['U'].reshape(-1, N); U = U / np.linalg.norm(U, axis=1, keepdims=True)
th = rlib.angles_from_vectors(U, ctx.edges)
tgt = rlib.helper_target(N + len(U))[N:]
thg = rlib.gauge_fix(th, ctx.tree, tgt)
d1 = rlib.decode_np(th, ctx.edges); d2 = rlib.decode_np(thg, ctx.edges)
print('decode(th) vs U', np.abs(d1 - U).max(), ' gauge: max |uu^T diff| proxy', np.abs(np.abs(d1) - np.abs(d2)).max(),
      'sign-consistent', np.abs(d1 - d2 * np.sign((d1 * d2).sum(1))[:, None]).max())
print('changed angles fraction', np.mean(np.abs(np.mod(th - thg + 1, 2) - 1) > 1e-12))
