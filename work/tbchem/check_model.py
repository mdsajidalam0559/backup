import time, numpy as np, torch
torch.set_num_threads(6)
from model import Model
t = time.time(); m = Model(); print('load', time.time() - t)
print('model', m.metrics_np(m.w0, m.W0))
t = time.time(); print('off  ', m.official(m.w0, m.W0), time.time() - t)
w = m.w0; print('|w|<1e-12:', (np.abs(w) < 1e-12).sum(), '|w|<1e-6:', (np.abs(w) < 1e-6).sum(), 'of', w.size)
wB = m.W0 + w.sum(1); print('min |wB|', np.abs(wB).min(), 'min |W|', np.abs(m.W0).min())
ev = np.linalg.eigvalsh(m.h1p_np(m.w0, m.W0)); print('ev min gap', np.diff(ev).min(), 'min |ev|', np.abs(ev).min(), 'neg', (ev < 0).sum())
# timing
wt = torch.tensor(w, requires_grad=True); Wt = torch.tensor(m.W0, requires_grad=True)
t = time.time()
for _ in range(3):
    r = m.metrics_t(wt, Wt); (r['leff'] + r['e1sq'] + r['e2sq']).backward()
print('eval+grad', (time.time() - t) / 3)
# perturbed random point check vs official
rng = np.random.default_rng(0)
w2 = w * (1 + 1e-3 * rng.standard_normal(w.shape)); W2 = m.W0 + 1e-3 * rng.standard_normal(m.W0.shape)
print('pairing same:', np.array_equal(m.pairing(w2, W2), m.pair))
a = m.metrics_np(w2, W2); b = m.official(w2, W2)
for k in a: print(k, a[k], b[k], a[k] - b[k])
