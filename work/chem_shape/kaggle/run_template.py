"""Private compute: DF-THC table shape study (stage 1). Two jobs, one per GPU, each a split of the (9,127,46)
continuous parent into a many-group shape followed by long L-BFGS (fp32 direct loss, fp64 tail).
Uses lib.py / grow_prune.py from the inputs dataset; split.py is embedded below."""
import glob, os, shutil, subprocess, sys, time
def find(n):
    h = sorted(glob.glob(f'/kaggle/input/**/{n}', recursive=True)); assert h, n; return h[0]
W = '/kaggle/working'
CODE = os.path.dirname(find('grow_prune.py'))
for f in ('lib.py', 'opt.py', 'grow_prune.py'): shutil.copy(f'{CODE}/{f}', f'{W}/{f}')
open(f'{W}/split.py', 'w').write(SPLIT_SRC)
PARENT = find('final_9_127_46.npz')
env = dict(os.environ, OPTLAB_MS=find('Ms.npz'), OMP_NUM_THREADS='2')
subprocess.run('nvidia-smi --query-gpu=name,memory.total --format=csv', shell=True)
SECONDS = float(os.environ.get('SECS', 'JOBSECS'))
JOBS = JOBLIST
procs = []
for g, (tag, args) in enumerate(JOBS):
    lg = open(f'{W}/{tag}.log', 'w')
    cmd = [sys.executable, f'{W}/split.py', '--init', PARENT] + args + ['--seconds', str(SECONDS), '--device', 'cuda',
           '--dtype', 'fp32', '--fp64-frac', '0.25', '--out', f'{W}/{tag}']
    procs.append((subprocess.Popen(cmd, cwd=W, stdout=lg, stderr=subprocess.STDOUT, env=dict(env, CUDA_VISIBLE_DEVICES=str(g % 2))), tag, lg))
    print('started', tag, cmd, flush=True)
while any(p.poll() is None for p, _, _ in procs): time.sleep(60)
for p, tag, lg in procs:
    lg.close(); print('==', tag, 'exit', p.returncode, flush=True)
    subprocess.run(f'grep -E "parent|split|sweep 6|REFINE|Error|Traceback" {W}/{tag}.log | cut -c1-170', shell=True)
print('ALL DONE', flush=True)
