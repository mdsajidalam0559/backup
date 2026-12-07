"""Private Kaggle CPU notebook: run the UNMODIFIED official DQI verifier (competition data) on our DQI file(s),
salts "" and "alt-salt-1". Locally the verifier is OOM-killed in circuit.reaction_depth() (peak > 8.8 GB); a Kaggle
CPU session has 30 GB.

kickmix: the competition's kickmix.so is built for CPython 3.13 and needs GLIBCXX_3.4.32 / GLIBC_2.34. The run tries,
in order:
  A. this notebook's Python + the competition kickmix.so (works only if Kaggle's Python is 3.13 with a new libstdc++);
  B. the bundled relocatable CPython 3.13.18 + numpy 2.5.4 runtime (conda-forge, dataset file py313_runtime.pyenv,
     a tar.gz) + the competition kickmix.so  <- expected path (verified locally: A fails on GLIBCXX_3.4.32, B works);
  C. fallback only: this notebook's Python 3.12 + PyPI kickmix 1.0.0 (cp312 wheel contents, bundled). This is NOT the
     competition build (bit-exact on our local baselines); results from C are labelled as such.
Outputs: /kaggle/working/dqi_<ticket>_<salt>.json and a summary at /kaggle/working/summary.json.
Env overrides for a local dry run: KAGGLE_INPUT (default /kaggle/input), WORKDIR (default /kaggle/working),
DQI_SMOKE=1 (select the interpreter and load the circuit only; skip the verifier).
"""
import glob, hashlib, json, os, subprocess, sys, tarfile, time

INP = os.environ.get('KAGGLE_INPUT', '/kaggle/input')
W = os.environ.get('WORKDIR', '/kaggle/working')
TMP = os.environ.get('RT_DIR', '/tmp/py313rt')
SALTS = ['', 'alt-salt-1']
TICKETS = {  # file name -> expected sha256
    'dqi_e368_r0134.kmb': 'f8b5352ec9b8eee7cb8558b54bb62fcd5eaaa1f8bd7b28e4f8e0ef459ef471f4',
}
EXPECT = {  # sha256 of the competition files as downloaded locally on 2026-11-13
    'verify_submission_dqi.py': 'f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65',
    'kickmix.so': 'c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e',
}
os.makedirs(W, exist_ok=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 23), b''):
            h.update(b)
    return h.hexdigest()


def find(pattern):
    hits = sorted(glob.glob(f'{INP}/**/{pattern}', recursive=True))
    assert hits, f'{pattern} not found under {INP}'
    return hits[0]


def sh(cmd):
    print('$', cmd, flush=True)
    subprocess.run(cmd, shell=True, check=False)


sh('python -V; uname -a; free -g; nproc; ldd --version | head -1')
verifier = find('verifiers/dqi/verify_submission_dqi.py')
kmdir = os.path.dirname(find('kickmix/kickmix.so'))
print('verifier', verifier, sha(verifier), 'expected match:', sha(verifier) == EXPECT['verify_submission_dqi.py'])
print('kickmix.so', kmdir, sha(f'{kmdir}/kickmix.so'), 'expected match:',
      sha(f'{kmdir}/kickmix.so') == EXPECT['kickmix.so'])
TEST = 'import sys, numpy, kickmix as km; print(sys.version.split()[0], numpy.__version__, km.__file__)'


def works(py, env):
    r = subprocess.run([py, '-c', TEST], env=env, capture_output=True, text=True)
    print('  try', py, '->', (r.stdout + r.stderr).strip()[-400:], flush=True)
    return r.returncode == 0


def choose():
    base = {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'PYTHONHOME')}
    env = dict(base, PYTHONPATH=kmdir)
    if works(sys.executable, env):
        return 'A: notebook python + competition kickmix.so', sys.executable, env
    rt = find('py313_runtime.pyenv')
    if not os.path.exists(f'{TMP}/bin/python3.13'):
        os.makedirs(TMP, exist_ok=True)
        with tarfile.open(rt) as t:
            t.extractall(TMP)
    ld = f'{TMP}/lib' + (':' + base['LD_LIBRARY_PATH'] if base.get('LD_LIBRARY_PATH') else '')
    env = dict(base, PYTHONPATH=kmdir, LD_LIBRARY_PATH=ld)
    if works(f'{TMP}/bin/python3.13', env):
        return 'B: bundled CPython 3.13 + competition kickmix.so', f'{TMP}/bin/python3.13', env
    env = dict(base, PYTHONPATH=os.path.dirname(find('qcc*/kickmix.cpython-312-x86_64-linux-gnu.so')))
    if works(sys.executable, env):
        return 'C: FALLBACK notebook python + PyPI kickmix 1.0.0 (not the competition build)', sys.executable, env
    raise SystemExit('no working kickmix interpreter')


how, py, env = choose()
print('USING', how, py, flush=True)
summary = {'kickmix_path': how, 'verifier_sha256': sha(verifier), 'results': {}}
for name, want in TICKETS.items():
    tk = find(name)
    got = sha(tk)
    print(name, got, 'expected match:', got == want, flush=True)
    if os.environ.get('DQI_SMOKE'):
        r = subprocess.run([py, '-c', f'import kickmix as km; c = km.Circuit.from_file({tk!r}, "kmb"); '
                            'print("loaded", c.num_qubits, len(c), c.operation_statistics().num_toffoli_like)'],
                           env=env, capture_output=True, text=True)
        print(r.stdout, r.stderr[-2000:], flush=True)
        continue
    for salt in SALTS:
        tag = salt or 'salt0'
        out = f'{W}/dqi_{name[:-4]}_{tag}.json'
        res = None
        for workers in (4, 1):
            t0 = time.time()
            r = subprocess.run([py, verifier, tk, '--max-workers', str(workers), '--salt', salt], env=env,
                               cwd=os.path.dirname(os.path.dirname(verifier)), capture_output=True, text=True)
            print(f'{name} salt {salt!r} workers {workers}: rc {r.returncode}, {time.time() - t0:.0f} s', flush=True)
            if r.returncode == 0 or r.stdout.strip().startswith('{'):
                res = r.stdout
                break
            print(r.stderr[-3000:], flush=True)
        if res is None:
            summary['results'][f'{name}:{tag}'] = 'FAILED TO RUN'
            continue
        open(out, 'w').write(res)
        d = json.loads(res)
        keep = {k: d.get(k) for k in ('status', 'score', 'value_errors', 'phase_errors', 'repetition_factor',
                                      'toffoli_count', 'max_toffoli_count', 'num_qubits', 'circuit_sha256',
                                      'reaction_depth', 'error')}
        print(json.dumps(keep, indent=1), flush=True)
        summary['results'][f'{name}:{tag}'] = keep
json.dump(summary, open(f'{W}/summary.json', 'w'), indent=1)
print(json.dumps(summary, indent=1))
