"""Private compute notebook: from-scratch DF-THC training of several (R, B, C) shapes on Kaggle GPUs.

Measures the attainable continuous error_2 floor of each shape with the starter kit's trainer (rho = 0: lambda_eff
is provably pinned at ~46.8, so only accuracy matters here). Two shapes run at once, one per GPU.
Outputs: /kaggle/working/<shape>.npz and <shape>.log.
"""
import glob
import os
import subprocess
import sys
import time

EPOCHS = int(os.environ.get('EPOCHS', '150000'))
SHAPES = [(4, 143, 120), (5, 143, 90), (6, 135, 70)]


def sh(cmd):
    print('$', cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=False)


# JAX with CUDA and optax.
try:
    import jax  # noqa: F401
    ok = any(d.platform == 'gpu' for d in __import__('jax').devices())
except Exception:
    ok = False
if not ok:
    sh(f'{sys.executable} -m pip install -q -U "jax[cuda12]" optax h5py')
else:
    sh(f'{sys.executable} -m pip install -q optax h5py')
sh(f'{sys.executable} -c "import jax; print(jax.__version__, jax.devices())"')
sh('nvidia-smi --query-gpu=name,memory.total --format=csv')

roots = glob.glob('/kaggle/input/**/starter_kit/dfthc', recursive=True)
assert roots, 'starter kit dataset not attached'
STARTER = os.path.dirname(roots[0])
FCIDUMP = os.path.join(os.path.dirname(STARTER), 'FeMoCo76o113e.fcidump')
assert os.path.exists(FCIDUMP), FCIDUMP
print('starter kit:', STARTER, flush=True)

TRAIN = r'''
import os, sys, time, json
sys.path.insert(0, os.environ["STARTER"]); os.chdir(os.environ["STARTER"])
from starter.task1_factorization import train_df_thc_qaggle as T
R, B, C, E = (int(x) for x in sys.argv[1:5]); out = sys.argv[5]
t0 = time.time()
params, values = T.train_df_thc(os.environ["FCIDUMP"], -22140.27335, rank=R, bases=B, copies=C, epochs=E,
                                lr=1e-3, epsilon_dfthc=0.005, rho=0.0, seed=0, print_interval=1000,
                                output_file=out)
keys = [k for k in ("epsilon_fro", "Lambda", "E_gap", "lambda_eff") if k in values]
print("FINAL", json.dumps({k: float(values[k]) for k in keys}), f"{time.time()-t0:.0f}s", flush=True)
'''
open('/kaggle/working/train_one.py', 'w').write(TRAIN)
env = dict(os.environ, STARTER=STARTER, FCIDUMP=FCIDUMP, XLA_PYTHON_CLIENT_PREALLOCATE='false')

ngpu = max(1, len([l for l in subprocess.run('nvidia-smi -L', shell=True, capture_output=True, text=True).stdout.splitlines() if l.strip()]))
queue = list(SHAPES)
running = []
while queue or running:
    while queue and len(running) < ngpu:
        R, B, C = queue.pop(0)
        gpu = len(running)
        tag = f'shape_{R}_{B}_{C}'
        log = open(f'/kaggle/working/{tag}.log', 'w')
        p = subprocess.Popen([sys.executable, '/kaggle/working/train_one.py', str(R), str(B), str(C), str(EPOCHS),
                              f'/kaggle/working/{tag}.npz'], stdout=log, stderr=subprocess.STDOUT,
                             env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu % ngpu)))
        running.append((p, tag, log, time.time()))
        print('started', tag, 'on gpu', gpu % ngpu, flush=True)
    time.sleep(30)
    for item in list(running):
        p, tag, log, t0 = item
        if p.poll() is not None:
            log.close(); running.remove(item)
            print('finished', tag, f'{time.time() - t0:.0f}s', flush=True)
            sh(f'grep -E "epoch .*000:|FINAL|Error|Traceback" /kaggle/working/{tag}.log | tail -8')
print('ALL DONE', flush=True)
