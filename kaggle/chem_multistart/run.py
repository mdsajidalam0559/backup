"""Private compute notebook: GPU multi-start (localized seed +/- near-duplicate motif) for DF-THC shapes.

GPU 0: control (8,143,44); GPU 1: (5,143,90). Each: 4 seeds x motif {0, 0.15}, 15 min of L-BFGS per run.
Outputs /kaggle/working/<shape>/ms_*.npz, results_*.json and logs.
"""
import glob, os, shutil, subprocess, sys, time

DS = os.path.dirname(next(iter(glob.glob('/kaggle/input/**/multistart.py', recursive=True))))
W = '/kaggle/working'
for f in ('lib.py', 'opt.py', 'multistart.py'):
    shutil.copy(f'{DS}/{f}', f'{W}/{f}')
env = dict(os.environ, OPTLAB_MS=f'{DS}/Ms.npz', OMP_NUM_THREADS='2')
subprocess.run('nvidia-smi --query-gpu=name,memory.total --format=csv', shell=True)
jobs = []
for gpu, (R, B, C) in enumerate([(8, 143, 44), (5, 143, 90)]):
    tag = f'{R}_{B}_{C}'
    log = open(f'{W}/ms_{tag}.log', 'w')
    p = subprocess.Popen([sys.executable, f'{W}/multistart.py', str(R), str(B), str(C), '4', '900', f'{W}/{tag}',
                          '--motif', '0.0,0.15', '--device', 'cuda'], cwd=W, stdout=log, stderr=subprocess.STDOUT,
                         env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu)))
    jobs.append((p, tag, log))
    print('started', tag, 'gpu', gpu, flush=True)
while any(p.poll() is None for p, _, _ in jobs):
    time.sleep(60)
for p, tag, log in jobs:
    log.close()
    print('==', tag, 'exit', p.returncode, flush=True)
    subprocess.run(f'grep -E "RESULT|RANK|Error|Traceback" {W}/ms_{tag}.log', shell=True)
print('ALL DONE', flush=True)
