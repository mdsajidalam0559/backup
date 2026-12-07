#!/usr/bin/env python3
"""mk_al_job.py SLUG NPZ DEL OUTERS -- build a private dataset sajid0559/SLUG-src (model.py, opt.py, NPZ) and a
private Kaggle CPU kernel (work/tools/kg/SLUG) that runs the
augmented-Lagrangian L-BFGS-B weight refit (work/tbchem_w37/opt.py + model.py) on NPZ at fixed angle words.
The competition data is mounted for the official dfthcsos modules. Push with: kaggle kernels push -p work/tools/kg/SLUG
"""
import base64, json, lzma, sys
from pathlib import Path

slug, npz, delta, outers = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
main = sys.argv[5] if len(sys.argv) > 5 else 'opt.py'  # e.g. iterstep.py (then 'outers' = its NITER)
root = Path('/home/sajid/Work/google_quantum_ai/work')
model = (root / 'tbchem_w37/model.py').read_text()
model = model.replace("sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/data/verifiers')",
                      "sys.path.insert(0, __import__('os').environ['VERIFIERS_DIR'])")
model = model.replace("SRC = '/home/sajid/Work/google_quantum_ai/external/r48_goodpjw/unz/dfthcsos/submission.npz'",
                      "SRC = 'submission.npz'")
assert "VERIFIERS_DIR" in model and "SRC = 'submission.npz'" in model
files = {'model.py': model.encode(), 'opt.py': (root / 'tbchem_w37/opt.py').read_bytes(),
         'submission.npz': Path(npz).read_bytes(), 'iterstep.py': (root / 'tbchem_w37/iterstep.py').read_bytes()}
dsd = root / 'tools' / 'kg' / (slug + '-src')
dsd.mkdir(parents=True, exist_ok=True)
for k, v in files.items():
    (dsd / k).write_bytes(v)
(dsd / 'dataset-metadata.json').write_text(json.dumps({"title": slug + "-src", "id": f"sajid0559/{slug}-src",
    "licenses": [{"name": "CC0-1.0"}]}, indent=1))
code = f'''import base64, glob, lzma, os, subprocess, sys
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
args = [{json.dumps(outers)}] if {json.dumps(main)} == 'iterstep.py' else [{json.dumps(delta)}, {json.dumps(outers)}]
r = subprocess.run([sys.executable, '-u', {json.dumps(main)}] + args, env=env)
for k in ('model.py', 'opt.py', 'iterstep.py'):
    (W / k).unlink()
print(open('opt_log.txt').read()[-4000:], flush=True)
sys.exit(r.returncode)
'''
d = root / 'tools' / 'kg' / slug
d.mkdir(parents=True, exist_ok=True)
(d / 'run.py').write_text(code)
meta = {"id": f"sajid0559/{slug}", "title": slug.replace('-', ' '), "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": False, "dataset_sources": [f"sajid0559/{slug}-src"],
        "competition_sources": ["google-verifiable-quantum-circuit-compilation"], "kernel_sources": [],
        "model_sources": []}
(d / 'kernel-metadata.json').write_text(json.dumps(meta, indent=1))
print('built', d, 'and', dsd)
