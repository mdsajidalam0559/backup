import base64, glob, lzma, os, subprocess, sys
from pathlib import Path
hits = glob.glob('/kaggle/input/**/verifiers/dfthcsos/verify.py', recursive=True)
assert hits, 'competition data not mounted'
vdir = str(Path(hits[0]).parent.parent)
print('verifiers at', vdir, flush=True)
W = Path('/kaggle/working'); os.chdir(W)
src = Path(glob.glob('/kaggle/input/**/opt.py', recursive=True)[0]).parent
for k in ('model.py', 'opt.py', 'iterstep.py', 'submission.npz'):
    (W / k).write_bytes((src / k).read_bytes())
env = dict(os.environ, VERIFIERS_DIR=vdir)
args = ["400"] if "iterstep.py" == 'iterstep.py' else ["0", "400"]
r = subprocess.run([sys.executable, '-u', "iterstep.py"] + args, env=env)
for k in ('model.py', 'opt.py', 'iterstep.py'):
    (W / k).unlink()
print(open('opt_log.txt').read()[-4000:], flush=True)
sys.exit(r.returncode)
