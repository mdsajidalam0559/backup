"""Private compute: trim the public (8,143,44) DF-THC table to fewer vectors per group (OBS + L-BFGS, converged
stages), fp32 bulk + fp64 tail, long final polish. One target per GPU: 8,129,44 and 8,133,44."""
import glob, os, shutil, subprocess, sys, time
def find(n):
    h = glob.glob(f'/kaggle/input/**/{n}', recursive=True); assert h, n; return h[0]
W = '/kaggle/working'
CODE = os.path.dirname(find('grow_prune.py'))
for f in ('lib.py', 'opt.py', 'grow_prune.py'): shutil.copy(f'{CODE}/{f}', f'{W}/{f}')
env = dict(os.environ, OPTLAB_MS=find('Ms.npz'), OPTLAB_PUBLIC=find('public_state.npz'), OMP_NUM_THREADS='2')
subprocess.run('nvidia-smi --query-gpu=name,memory.total --format=csv', shell=True)
procs = []
for g, t in enumerate(['8,129,44', '8,133,44']):
    tag = 'trim_' + t.replace(',', '_'); lg = open(f'{W}/{tag}.log', 'w')
    cmd = [sys.executable, f'{W}/grow_prune.py', '--target', t, '--init', 'public', '--prune', 'obsw', '--schedule', 'geometric',
           '--sweeps', '2', '--dtype', 'fp32', '--fp64-frac', '0.25', '--stage-rtol', '5e-4', '--grow-seconds', '1200',
           '--stages', '7', '--stage-seconds', '1500', '--final-seconds', '4500', '--polish-seconds', '1200',
           '--device', 'cuda', '--out', f'{W}/{tag}']
    procs.append((subprocess.Popen(cmd, cwd=W, stdout=lg, stderr=subprocess.STDOUT, env=dict(env, CUDA_VISIBLE_DEVICES=str(g))), tag, lg))
    print('started', tag, flush=True)
while any(p.poll() is None for p, _, _ in procs): time.sleep(60)
for p, tag, lg in procs:
    lg.close(); print('==', tag, 'exit', p.returncode, flush=True)
    subprocess.run(f'grep -E "STAGE|FINAL|Error|Traceback" {W}/{tag}.log | cut -c1-160', shell=True)
print('ALL DONE', flush=True)
