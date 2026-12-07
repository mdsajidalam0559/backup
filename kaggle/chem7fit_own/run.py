"""Private compute: 7-bit DF-THC shape study.
GPU0/1: (9,127,46)+zero-weight 10th group -> (10,110,41) and (10,108,40) by OBS pruning / column truncation with converged stages, long polish."""
import glob, os, shutil, subprocess, sys, time
def find(n):
    h = glob.glob(f'/kaggle/input/**/{n}', recursive=True); assert h, n; return h[0]
W = '/kaggle/working'
CODE = os.path.dirname(find('grow_prune.py'))
for f in ('lib.py', 'opt.py', 'grow_prune.py'): shutil.copy(f'{CODE}/{f}', f'{W}/{f}')
env = dict(os.environ, OPTLAB_MS=find('Ms.npz'), OMP_NUM_THREADS='2')
subprocess.run('nvidia-smi --query-gpu=name,memory.total --format=csv', shell=True)
COMMON = ['--dtype', 'fp32', '--fp64-frac', '0.25', '--device', 'cuda', '--prune', 'obsw', '--sweeps', '2']
JOBS = [
    ('shape_10_110_41', ['--init', find('tb10.npz'), '--target', '10,110,41', '--schedule', 'geometric',
                         '--stage-rtol', '5e-4', '--grow-seconds', '1800', '--stages', '12', '--stage-seconds', '900',
                         '--final-seconds', '7200', '--polish-seconds', '1800']),
    ('shape_10_108_40', ['--init', find('tb10.npz'), '--target', '10,108,40', '--schedule', 'geometric',
                         '--stage-rtol', '5e-4', '--grow-seconds', '1800', '--stages', '12', '--stage-seconds', '900',
                         '--final-seconds', '7200', '--polish-seconds', '1800']),
]
procs = []
for g, (tag, args) in enumerate(JOBS):
    lg = open(f'{W}/{tag}.log', 'w')
    cmd = [sys.executable, f'{W}/grow_prune.py'] + args + COMMON + ['--out', f'{W}/{tag}']
    procs.append((subprocess.Popen(cmd, cwd=W, stdout=lg, stderr=subprocess.STDOUT, env=dict(env, CUDA_VISIBLE_DEVICES=str(g))), tag, lg))
    print('started', tag, flush=True)
while any(p.poll() is None for p, _, _ in procs): time.sleep(60)
for p, tag, lg in procs:
    lg.close(); print('==', tag, 'exit', p.returncode, flush=True)
    subprocess.run(f'grep -E "STAGE|FINAL|Error|Traceback" {W}/{tag}.log | cut -c1-170', shell=True)
print('ALL DONE', flush=True)
