"""Private compute: weight-table basin survey at fixed words (e2 basins, relaxation bound, refit from far starts)."""
import glob, os, sys, time, subprocess, shutil
def find(n):
    h = glob.glob(f'/kaggle/input/**/{n}', recursive=True); assert h, n; return h[0]
W = '/kaggle/working'
shutil.copy(find('lamlib.py'), f'{W}/lamlib.py')
CACHE = find('fast_cache.npz')
subprocess.run('nvidia-smi --query-gpu=name,memory.total --format=csv', shell=True)
JOB = r'''
import sys, time, numpy as np, torch
sys.path.insert(0, '/kaggle/working')
from lamlib import *
job = sys.argv[1]; FM = Fast(sys.argv[2], 'cuda' if torch.cuda.is_available() else 'cpu'); torch.set_num_threads(2); R, B, C = FM.R, FM.B, FM.C
def log(s): print(f'[{job}] {s}', flush=True)
w0 = FM.w0; wB0 = FM.W0 + w0.sum(1); sd = w0.std()
# timing
t = time.time()
for _ in range(20): FM.fg(FM.pack(w0, wB0))
log(f'eval time {(time.time() - t) / 20 * 1e3:.2f} ms; start {FM.true_metrics(w0, wB0)}')
if job == 'A':
    out = {}
    for mode, noise, seed in [('add', 0.0, 0), ('add', 0.1, 1), ('add', 0.3, 1), ('add', 1.0, 1), ('rand', 1.0, 2), ('rand', 0.3, 3), ('add', 0.3, 4), ('rand', 1.0, 5)]:
        rng = np.random.default_rng(seed)
        w = (w0 + noise * sd * rng.standard_normal(w0.shape)) if mode == 'add' else noise * sd * rng.standard_normal(w0.shape)
        tag = f'e2_{mode}_{noise}_{seed}'
        ws, e = e2min(FM, w, iters=40000, seconds=600, log=log, tag=tag)
        log(f'RESULT {tag} e2min = {e:.6f} mHa dist-to-w0 {np.linalg.norm(ws - w0):.4f}')
        out[tag] = ws
    np.savez_compressed('/kaggle/working/e2min_states.npz', **out)
else:
    ws, e = e2min(FM, w0, iters=40000, seconds=300, log=log, tag='base')
    # refit with the true objective from the e2-min point (does it come back to 46.917982?)
    x = FM.pack(ws, wB0)
    x, y, mu = refit(FM, x, outer=14, iters=1500, log=log, seconds=1200)
    w, wB = FM.unpack_np(x); log(f'REFIT-from-e2min: {FM.true_metrics(w, wB)}')
    np.savez_compressed('/kaggle/working/refit_from_e2min.npz', w=w, H2_I=wB, y=y)
    for eps in (1e-7,):
        wl, wBl, yl = lb_relax(FM, w0, wB0, eps=eps, outer=12, iters=2500, log=log, seconds=1500)
        np.savez_compressed(f'/kaggle/working/lb_{eps}.npz', w=wl, H2_I=wBl, y=yl)
log('DONE')
'''
open(f'{W}/job.py', 'w').write(JOB)
procs = []
for g, j in enumerate(['A', 'B']):
    procs.append(subprocess.Popen([sys.executable, f'{W}/job.py', j, CACHE], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), OMP_NUM_THREADS='2')))
for p in procs: p.wait()
print('ALL DONE', flush=True)
