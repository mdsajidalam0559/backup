"""Private compute notebook (chem7): continuous DF-THC parents for cheaper 7-bit shapes, warm-started from
ThemBones' (9,127,46) table (relaxed continuously), by gradual pruning with long float32/float64-difference L-BFGS
(tools/chem_factor_fit.py `dlbfgs`, ThemBones' milestone generators, Apache-2.0, credit ThemBones).

Decision quantity: the continuous error_2 at the target shape. ThemBones' rounded parent was 12.18 mHa (148.45 mHa^2);
the 7-bit rounding race adds ~250 mHa^2, so a parent must reach <= ~12.2 mHa to land under 20 mHa.

Jobs (one queue per GPU):
  ctl127   control: (9,127,46) relaxed point polished with the same budget (the reference level on GPU)
  p110     (9,110,46): 17 single-vector drops per group, each followed by STAGE dlbfgs iterations
  g10_108  (10,108,42): + group 10 (add_group.py, exact block weights) -> drop 4 columns/group -> 19 vector drops
Outputs: /kaggle/working/<tag>/{log.txt, best_*.npz, last.npz}.
"""
import glob, os, shutil, subprocess, sys, time

W = '/kaggle/working'


def sh(cmd):
    print('$', cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=False)


def find(pattern):
    hits = sorted(glob.glob(f'/kaggle/input/**/{pattern}', recursive=True))
    assert hits, f'{pattern} not found under /kaggle/input'
    return hits[0]

try:
    import jax
    ok = any(d.platform == 'gpu' for d in jax.devices())
except Exception:
    ok = False
try:
    import optax  # noqa: F401
except Exception:
    sh(f'{sys.executable} -m pip install -q optax')
if not ok:
    sh(f'{sys.executable} -m pip install -q -U "jax[cuda12]"')
sh(f'{sys.executable} -c "import jax, optax; print(jax.__version__, optax.__version__, jax.devices())"')
sh('nvidia-smi --query-gpu=name,memory.total --format=csv; nproc')

VER = os.path.dirname(os.path.dirname(find('dfthcsos/verify.py')))
QD = f'{W}/qccdata'
if not os.path.exists(f'{QD}/verifiers'):
    shutil.copytree(VER, f'{QD}/verifiers')
os.makedirs(f'{QD}/kickmix', exist_ok=True)
TOOLS = os.path.dirname(find('tbtools/chem_factor_fit.py'))
DS = os.path.dirname(TOOLS)
shutil.copytree(TOOLS, f'{W}/tools', dirs_exist_ok=True)
START = f'{DS}/starts/relax127.npz'
STAGE = int(os.environ.get('STAGE', '4000'))
FINAL = int(os.environ.get('FINAL', '60000'))
env0 = dict(os.environ, QCC_DATA=QD, XLA_PYTHON_CLIENT_PREALLOCATE='false', OMP_NUM_THREADS='2')

def drops(kind, n):
    return ';'.join(f'{kind}:1;dlbfgs:{STAGE}' for _ in range(n))

JOBS = [  # (tag, start, phases, pre-step)
    ('p110', START, f'dlbfgs:{STAGE};' + drops('dropb', 17) + f';dlbfgs:{FINAL}', None),
    ('g10_108', f'{W}/start_10.npz', f'dlbfgs:{STAGE};' + drops('dropc', 4) + ';' + drops('dropb', 19) + f';dlbfgs:{FINAL}', 'add_group'),
    ('ctl127', START, f'dlbfgs:{17 * STAGE + FINAL}', None),
    ('g10_110', f'{W}/start_10.npz', f'dlbfgs:{STAGE};' + drops('dropc', 4) + ';' + drops('dropb', 17) + f';dlbfgs:{FINAL}', 'add_group'),
]
if not os.path.exists(f'{W}/start_10.npz'):
    sh(f'cd {W} && QCC_DATA={QD} {sys.executable} {DS}/add_group.py {START} {W}/start_10.npz --sweeps 6')
try:
    NGPU = max(1, len([d for d in jax.devices() if d.platform == 'gpu']))
except Exception:
    NGPU = 1
queues = [JOBS[g::NGPU] for g in range(NGPU)]


def runq(g):
    for tag, start, phases, _ in queues[g]:
        env = dict(env0, CUDA_VISIBLE_DEVICES=str(g))
        cmd = [sys.executable, f'{W}/tools/chem_factor_fit.py', start, f'{W}/{tag}', '--phases', phases, '--fade', '0',
               '--report', '1000', '--chunk', '500', '--save', '5000', '--precond']
        print(f'GPU {g}: {tag}: {phases[:200]}...', flush=True)
        subprocess.run(cmd, env=env, stdout=open(f'{W}/{tag}.out', 'a'), stderr=subprocess.STDOUT)

import threading
th = [threading.Thread(target=runq, args=(g,)) for g in range(NGPU)]
[t.start() for t in th]
t0 = time.time()
while any(t.is_alive() for t in th):
    time.sleep(600)
    for tag, *_ in JOBS:
        if os.path.exists(f'{W}/{tag}.out'):
            ln = [l for l in open(f'{W}/{tag}.out').read().splitlines() if 'error_2' in l]
            print(f'[{(time.time() - t0) / 60:6.1f} min] {tag}: {ln[-1][:160] if ln else "-"}', flush=True)
for tag, *_ in JOBS:
    sh(f'grep -v "^  " {W}/{tag}.out | tail -n 30')
shutil.rmtree(QD, ignore_errors=True); shutil.rmtree(f'{W}/tools', ignore_errors=True)
