"""Private compute notebook (chem7): 7-bit rounding of continuous DF-THC parents with ThemBones' race recipe.

Rounding engine: tools/chem_t10_frelgcjl.py from ThemBones' milestone generators (Apache-2.0, credit ThemBones),
unchanged except for the QCC_DATA environment override. The command line is the one of their race tickets
(tools/sh/chem_t10_s5tick.sh): fine4 schedule, sdyn + conditional ranking, LM windows, relation placement (--fp --relp)
on a relation layout. One job per GPU (T4 x 2). Every job writes /kaggle/working/<tag>/ (log.txt, state.npz,
state_<share>.npz, rounded.npz at the end). A job stopped by its time budget RESUMES from state.npz when the folder is
present: attach this notebook's previous output as a kernel source (RESUME_FROM below) and run again.

Dataset (sajid0559/qcc-chem7-round): tbtools/ (ThemBones' chem tools), parents/*.npz (U (R,B,76), W (R,B,C)),
rel/*.txt (relation layouts), tree/*.npz (edges). Competition data: verifiers/dfthcsos (FCIDUMP, shifts).
"""
import glob, json, os, shutil, subprocess, sys, time

W = '/kaggle/working'
T0 = time.time()


def sh(cmd):
    print('$', cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=False)


def find(pattern):
    hits = sorted(glob.glob(f'/kaggle/input/**/{pattern}', recursive=True))
    assert hits, f'{pattern} not found under /kaggle/input'
    return hits[0]

# ---- environment: JAX with CUDA (Kaggle image has it), optax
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
sh('nvidia-smi --query-gpu=name,memory.total --format=csv; nproc; free -g')

# ---- data and tools
VER = os.path.dirname(os.path.dirname(find('dfthcsos/verify.py')))           # .../verifiers
QD = f'{W}/qccdata'
os.makedirs(QD, exist_ok=True)
if not os.path.exists(f'{QD}/verifiers'):
    shutil.copytree(VER, f'{QD}/verifiers')                                   # writable copy (pycache)
os.makedirs(f'{QD}/kickmix', exist_ok=True)
TOOLS = os.path.dirname(find('tbtools/chem_t10_frelgcjl.py'))
DS = os.path.dirname(TOOLS)
shutil.copytree(TOOLS, f'{W}/tools', dirs_exist_ok=True)

# ---- jobs: (tag, parent file, relation layout, tree file, extra args). One per GPU, in order.
BUDGET_MIN = float(os.environ.get('BUDGET_MIN', '660'))      # per job; Kaggle sessions end at 12 h
JOBS = [
    ('r_9_110_46_a', 'parents/p_9_110_46.npz', 'rel/rel_G10P57x_r1.txt', 'tree/tree_tb.npz', []),
    ('r_9_110_46_b', 'parents/p_9_110_46.npz', 'rel/rel_G10P57x_r1.txt', 'tree/tree_tb.npz', ['--order-jitter', '0.05', '--order-seed', '1']),
]
RESUME_FROM = sorted(glob.glob('/kaggle/input/**/r_*/state.npz', recursive=True))   # previous version's output, if attached
try:
    NGPU = max(1, len([d for d in jax.devices() if d.platform == 'gpu']))
except Exception:
    NGPU = 1
NCPU = os.cpu_count() or 4


def recipe(par, out, rel, tree, sdyn_cpu, cond_cpus):
    # ThemBones' race ticket line (chem_t10_s5tick.sh), budget in --max-minutes.
    return [sys.executable, f'{W}/tools/chem_t10_frelgcjl.py', par, out, '--bits', '7', '--codes', '0:1:8-14',
            '--carriers', 'none', '--no-relations', '--no-pairs', '--schedule', 'fine4', '--iters', '10000',
            '--late-iters', '4000', '--late-from', '0.25', '--final', '20000', '--kappa', '2e-3', '--rank', 'sdyn',
            '--sdyn-cpu', str(sdyn_cpu), '--edges', tree, '--fp', '--relp', '@' + rel, '--relp-g', '--relp-g-rounds',
            '1', '--smart-protect', '--relp-e', 'exact', '--lm-until', '0.1', '--lm-lam-start', '1e-3',
            '--lm-stop-lam', '0.1', '--lm-steps', '15', '--lm-seconds', '300', '--rank-cond', '0.01',
            '--cond-cpus', cond_cpus, '--stop-at', '2.0',
            '--keep-states', '0.01,0.04,0.1,0.25,0.4,0.6,0.75,0.8,0.9,0.95', '--max-minutes', str(BUDGET_MIN),
            '--lm2-from', '0.75', '--lm2-until', '1.0', '--lm2-steps', '30', '--lm2-seconds', '600']


procs = []
for g, (tag, par, rel, tree, extra) in enumerate(JOBS[:NGPU]):
    out = f'{W}/{tag}'
    prev = [p for p in RESUME_FROM if f'/{tag}/' in p]
    if prev and not os.path.exists(f'{out}/state.npz'):
        shutil.copytree(os.path.dirname(prev[0]), out, dirs_exist_ok=True)
        print(f'{tag}: resuming from {os.path.dirname(prev[0])}', flush=True)
    os.makedirs(out, exist_ok=True)
    half = max(1, NCPU // NGPU)
    cpus = list(range(g * half, (g + 1) * half))
    sdyn, cond = cpus[0], ','.join(str(c) for c in (cpus[1:] or cpus))
    env = dict(os.environ, QCC_DATA=QD, CUDA_VISIBLE_DEVICES=str(g), XLA_PYTHON_CLIENT_PREALLOCATE='false',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', T10_ASSIGN_EVERY='3')
    cmd = recipe(f'{DS}/{par}', out, f'{DS}/{rel}', f'{DS}/{tree}', sdyn, cond) + extra
    print(f'GPU {g}: {tag}\n  ' + ' '.join(cmd), flush=True)
    procs.append((tag, subprocess.Popen(cmd, env=env, stdout=open(f'{out}/stdout.txt', 'a'), stderr=subprocess.STDOUT)))

while any(p.poll() is None for _, p in procs):
    time.sleep(300)
    for tag, p in procs:
        try:
            last = open(f'{W}/{tag}/log.txt').read().strip().splitlines()[-1][:220]
        except Exception:
            last = '(no log yet)'
        print(f'[{(time.time() - T0) / 60:6.1f} min] {tag}: {last}', flush=True)
for tag, p in procs:
    print(tag, 'exit', p.returncode, flush=True)
    sh(f'tail -n 25 {W}/{tag}/log.txt; tail -n 15 {W}/{tag}/stdout.txt; ls -la {W}/{tag}')
shutil.rmtree(QD, ignore_errors=True)
shutil.rmtree(f'{W}/tools', ignore_errors=True)
