"""Private compute notebook: preconditioned, Marquardt-damped Gauss-Newton on DF-THC error_2 (Kaggle T4 x2).

Builds the target (two-electron integrals + the verifier's fixed symmetry shift S) from the competition data with
the official dfthcsos code, then runs tools/chem_lm.py from the private dataset on two starting points in parallel,
one per GPU. Outputs: /kaggle/working/lm_<name>.npz and .log.
"""
import glob
import os
import shutil
import subprocess
import sys
import time

import numpy as np

VER = os.path.dirname(next(iter(glob.glob('/kaggle/input/**/verifiers/dfthcsos', recursive=True))))
sys.path.insert(0, VER)
from dfthcsos.scoreinfra.reference import load_reference, check_fcidump, load_fixed_shifts  # noqa: E402
from dfthcsos.scoreinfra.dfthc_math import symmetric_from_lower  # noqa: E402

DS = os.path.dirname(next(iter(glob.glob('/kaggle/input/**/chem_lm.py', recursive=True))))
W = '/kaggle/working'
os.makedirs(f'{W}/chem/public', exist_ok=True)
ref = load_reference(check_fcidump())
shifts = load_fixed_shifts()
S = np.asarray(symmetric_from_lower(shifts['Hsym_lower'], 76), dtype=np.float64)
np.savez(f'{W}/chem/public/state.npz', S=S)
np.save(f'{W}/chem/ref_tei_f32.npy', np.asarray(ref['tei'], dtype=np.float32))
shutil.copy(f'{DS}/chem_lm.py', f'{W}/chem_lm.py')
print('target built; tei', ref['tei'].shape, flush=True)
subprocess.run('nvidia-smi --query-gpu=name,memory.total --format=csv', shell=True)

jobs = []
for gpu, name in enumerate(['8_143_44', '6_143_64']):
    log = open(f'{W}/lm_{name}.log', 'w')
    cmd = [sys.executable, f'{W}/chem_lm.py', f'{DS}/start_{name}.npz', f'{W}/lm_{name}.npz', '--steps', '40', '--cg', '80',
           '--lam', '1e-1', '--marquardt', '--precond', '--probes', '8', '--chem-dir', f'{W}/chem']
    jobs.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                  env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))), name, log))
    print('started', name, 'on gpu', gpu, flush=True)
while any(p.poll() is None for p, _, _ in jobs):
    time.sleep(60)
for p, name, log in jobs:
    log.close()
    print('==', name, 'exit', p.returncode, flush=True)
    subprocess.run(f'grep -E "start|step" {W}/lm_{name}.log | tail -45', shell=True)
print('ALL DONE', flush=True)
