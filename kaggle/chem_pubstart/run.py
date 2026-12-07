"""Private compute notebook: PUBLIC-START merge-then-prune for cheaper DF-THC shapes (FeMoCo, N=76).

Public (8,143,44) table -> lossless group merges to R groups -> free column padding -> gradual OBS vector
pruning / column truncation with exact weight sweeps + L-BFGS after every step -> target (R,143,C).
fp32 (direct-residual loss) for the bulk of every stage, fp64 for the last quarter of every stage + final polish.

Two GPUs, one job queue per GPU. Outputs under /kaggle/working/<tag>/:
  stage_*.npz (U_r, W_r per group; U, W when the shape is uniform), final_R_B_C.npz (U, W), history.json, <tag>.log
Edit JOBS / budgets below. Total wall time ~= ceil(len(JOBS)/n_gpu) * PER_RUN seconds  (default 4 * ~100 min).
"""
import glob, os, shutil, subprocess, sys, time, json

def find(name):
    hits = glob.glob(f'/kaggle/input/**/{name}', recursive=True)
    assert hits, f'{name} not found under /kaggle/input'
    return hits[0]

W = '/kaggle/working'
CODE = os.path.dirname(find('grow_prune.py'))   # lib.py must come from here (env-configurable load_public)
for f in ('lib.py', 'opt.py', 'grow_prune.py'):
    shutil.copy(f'{CODE}/{f}', f'{W}/{f}')
env = dict(os.environ, OPTLAB_MS=find('Ms.npz'), OPTLAB_PUBLIC=find('public_state.npz'), OMP_NUM_THREADS='2')
subprocess.run('nvidia-smi --query-gpu=name,memory.total --format=csv', shell=True)
try:
    import torch; NGPU = max(torch.cuda.device_count(), 1)
except Exception:
    NGPU = 1

# ---- budgets (seconds). STAGE is a per-stage cap: stages that converge early (--stage-rtol) bank their
# unused time for later stages and the final stage, so the run still takes about PER_RUN in total.
# PER_RUN ~= GROW + STAGES*STAGE + FINAL + POLISH (+ ~3 s of CPU pruning/sweeps per stage)
GROW, STAGES, STAGE, FINAL, POLISH = 300, 40, 110, 600, 300
COMMON = ['--init', 'public', '--prune', 'obsw', '--schedule', 'geometric', '--sweeps', '2', '--dtype', 'fp32',
          '--fp64-frac', '0.25', '--stage-rtol', '2e-3', '--grow-seconds', str(GROW), '--stages', str(STAGES), '--stage-seconds', str(STAGE),
          '--final-seconds', str(FINAL), '--polish-seconds', str(POLISH), '--device', 'cuda']
# (target, merge mode, seed, extra args) -- priority order; the first job on GPU 0 also runs the fp32/fp64 benchmark
JOBS = [
    ('5,143,90', 'greedy', 0, ['--bench']),
    ('6,143,64', 'greedy', 0, []),
    ('5,143,90', 'random', 1, []),
    ('6,143,64', 'random', 1, []),
]  # v1: first 4 jobs only (~3.3 h on 2 GPUs); seeds 2 and (7,143,50) deferred to v2


def tag_of(j):
    return f"pub_{j[0].replace(',', '_')}_{j[1]}{j[2]}"

queues = [JOBS[g::NGPU] for g in range(NGPU)]
running = [None] * NGPU
done = []
while any(queues) or any(running):
    for g in range(NGPU):
        if running[g] is not None and running[g][0].poll() is not None:
            p, tag, lg = running[g]; lg.close(); done.append((tag, p.returncode)); running[g] = None
            print('== finished', tag, 'exit', p.returncode, flush=True)
            subprocess.run(f'grep -E "BENCH|STAGE|after prune|FINAL|Error|Traceback" {W}/{tag}.log | cut -c1-230', shell=True)
        if running[g] is None and queues[g]:
            j = queues[g].pop(0); tag = tag_of(j)
            lg = open(f'{W}/{tag}.log', 'w')
            cmd = [sys.executable, f'{W}/grow_prune.py', '--target', j[0], '--merge', j[1], '--seed', str(j[2]),
                   '--out', f'{W}/{tag}'] + COMMON + j[3]
            p = subprocess.Popen(cmd, cwd=W, stdout=lg, stderr=subprocess.STDOUT, env=dict(env, CUDA_VISIBLE_DEVICES=str(g)))
            running[g] = (p, tag, lg)
            print('started', tag, 'gpu', g, ' '.join(cmd), flush=True)
    time.sleep(30)

print('\n==== SUMMARY (exact error on the full packed M, mHa) ====', flush=True)
for tag, rc in done:
    try:
        h = json.load(open(f'{W}/{tag}/history.json'))
        print(tag, 'exit', rc, '|', ' '.join(f"{x['stage']}={x['error_mHa']:.2f}" for x in h), flush=True)
    except Exception as e:
        print(tag, 'exit', rc, 'no history', e, flush=True)
print('ALL DONE', flush=True)
