"""Private compute: long polish of the weight table at fixed words (high-precision model)."""
import glob, os, sys, time, subprocess, shutil
def find(n):
    h = glob.glob(f'/kaggle/input/**/{n}', recursive=True); assert h, n; return h[0]
W = '/kaggle/working'
for f in ('fast.py', 'fast2.py', 'alp.py', 'pncg.py', 'lb2.py', 'trn.py', 'fast_cache.npz'): shutil.copy(find(f), f'{W}/{f}')
os.makedirs(f'{W}/runs', exist_ok=True)
SEC = '36000'
jobs = [dict(tag='LA', env=dict(MU='1e4', UPD='1'), args=['400', '2000', '50']),
        dict(tag='LB', env=dict(MU='1e5', UPD='2'), args=['400', '2000', '120'])]
procs = []
for j in jobs:
    lg = open(f'{W}/{j["tag"]}.out', 'w')
    procs.append(subprocess.Popen([sys.executable, 'lb2.py', j['tag'], '-'] + j['args'], cwd=W, stdout=lg, stderr=subprocess.STDOUT,
                                  env=dict(os.environ, NT='2', OMP_NUM_THREADS='2', SECONDS=SEC, **j['env'])))
t0 = time.time(); seen = {j['tag']: 0 for j in jobs}
while any(p.poll() is None for p in procs):
    time.sleep(120)
    for j in jobs:
        try:
            L = open(f'{W}/runs/{j["tag"]}.log').read().splitlines()
            for l in L[seen[j['tag']]:]: print(l[:260], flush=True)
            seen[j['tag']] = len(L)
        except FileNotFoundError: pass
for j in jobs: print(open(f'{W}/{j["tag"]}.out').read()[-1500:])
print('ALL DONE', flush=True)
