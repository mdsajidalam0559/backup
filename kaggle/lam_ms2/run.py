"""Private compute: perturb-and-refit of the weight table at fixed words."""
import glob, os, sys, time, subprocess, shutil
def find(n):
    h = glob.glob(f'/kaggle/input/**/{n}', recursive=True); assert h, n; return h[0]
W = '/kaggle/working'
shutil.copy(find('lamlib.py'), f'{W}/lamlib.py')
CACHE = find('fast_cache.npz')
JOB = r'''
import sys, time, numpy as np, torch
sys.path.insert(0, '/kaggle/working')
from lamlib import *
job = sys.argv[1]; FM = Fast(sys.argv[2], 'cuda' if torch.cuda.is_available() else 'cpu'); torch.set_num_threads(2); R, B, C = FM.R, FM.B, FM.C
def log(s): print(f'[{job}] {s}', flush=True)
w0 = FM.w0; wB0 = FM.W0 + w0.sum(1); sd = w0.std()
t = time.time()
for _ in range(20): FM.fg(FM.pack(w0, wB0))
log(f'eval time {(time.time() - t) / 20 * 1e3:.2f} ms; start {FM.true_metrics(w0, wB0)}')
def gmix(rng, theta, npairs):
    M = np.concatenate([w0, wB0[:, None, :]], 1).copy()
    for r in range(R):
        for _ in range(npairs):
            i, j = rng.choice(C, 2, replace=False); th = theta * rng.standard_normal()
            a, b = M[r, :, i].copy(), M[r, :, j].copy()
            M[r, :, i] = a * np.cos(th) + b * np.sin(th); M[r, :, j] = -a * np.sin(th) + b * np.cos(th)
    return M[:, :-1, :], M[:, -1, :]
STARTS = {'A': [('mul', 0.1, 1), ('mul', 0.3, 3), ('mul', 0.03, 2), ('mul', 0.1, 4)],
          'B': [('gmix', 0.2, 1), ('add', 0.1, 3), ('gmix', 0.05, 2), ('add', 0.03, 4)]}[job]
out = {}
for mode, s, seed in STARTS:
    rng = np.random.default_rng(seed)
    if mode == 'mul': w = w0 * (1 + s * rng.standard_normal(w0.shape)); wB = wB0 * (1 + s * rng.standard_normal(wB0.shape))
    elif mode == 'add': w = w0 + s * sd * rng.standard_normal(w0.shape); wB = wB0.copy()
    else: w, wB = gmix(rng, s, 200)
    tag = f'{mode}_{s}_{seed}'
    log(f'START {tag}: {FM.true_metrics(w, wB)}')
    x = FM.pack(w, wB)
    x, y, mu = refit(FM, x, outer=12, iters=1000, log=log, seconds=1500)
    w, wB = FM.unpack_np(x); f, g = FM.fg(x)
    log(f'RESULT {tag}: est-feasible-lambda {f + float(y @ g):.8f} g={g} metrics {FM.true_metrics(w, wB)} dist {np.linalg.norm(w - w0):.4f}')
    out[tag + '_w'] = w; out[tag + '_wB'] = wB
    np.savez_compressed(f'/kaggle/working/states_{job}.npz', **out)
log('DONE')
'''
open(f'{W}/job.py', 'w').write(JOB)
procs = [subprocess.Popen([sys.executable, f'{W}/job.py', j, CACHE], env=dict(os.environ, OMP_NUM_THREADS='2')) for j in ['A', 'B']]
for p in procs: p.wait()
print('ALL DONE', flush=True)
