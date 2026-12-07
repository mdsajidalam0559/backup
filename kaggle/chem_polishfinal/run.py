"""Private compute notebook: long polish of the public-start finals (5,143,90) 30.89 and (6,143,64) 28.84 mHa
(local runs with under-converged 150 s stages). Question: how far does a long L-BFGS polish bring them down?
One job per GPU; fp32 direct-residual bulk with fp64 tail, then fp64 polish."""
import glob, os, shutil, subprocess, sys, time, json
def find(n):
    h = glob.glob(f'/kaggle/input/**/{n}', recursive=True); assert h, n; return h[0]
W = '/kaggle/working'
CODE = os.path.dirname(find('grow_prune.py'))
for f in ('lib.py', 'opt.py', 'grow_prune.py'): shutil.copy(f'{CODE}/{f}', f'{W}/{f}')
env = dict(os.environ, OPTLAB_MS=find('Ms.npz'), OMP_NUM_THREADS='2')
subprocess.run('nvidia-smi --query-gpu=name,memory.total --format=csv', shell=True)
JOBS = [('5,143,90', 'final_5_143_90.npz'), ('6,143,64', 'final_6_143_64.npz')]
procs = []
for g, (t, f) in enumerate(JOBS):
    tag = 'polish_' + t.replace(',', '_'); lg = open(f'{W}/{tag}.log', 'w')
    cmd = [sys.executable, f'{W}/grow_prune.py', '--target', t, '--init', find(f), '--prune', 'obsw', '--grow-seconds', '0',
           '--stages', '1', '--stage-seconds', '5', '--final-seconds', '4800', '--polish-seconds', '900',
           '--dtype', 'fp32', '--fp64-frac', '0.25', '--device', 'cuda', '--out', f'{W}/{tag}'] + (['--bench'] if g == 0 else [])
    procs.append((subprocess.Popen(cmd, cwd=W, stdout=lg, stderr=subprocess.STDOUT, env=dict(env, CUDA_VISIBLE_DEVICES=str(g))), tag, lg))
    print('started', tag, flush=True)
while any(p.poll() is None for p, _, _ in procs): time.sleep(60)
for p, tag, lg in procs:
    lg.close(); print('==', tag, 'exit', p.returncode, flush=True)
    subprocess.run(f'grep -E "BENCH|STAGE|FINAL|evals=|Error|Traceback" {W}/{tag}.log | cut -c1-200 | tail -40', shell=True)
print('ALL DONE', flush=True)
