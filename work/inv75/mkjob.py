#!/usr/bin/env python3
"""mkjob.py SLUG MAIN.py [FILE ...] -- build a private Kaggle CPU script kernel in kg/SLUG that unpacks the
given files (base64+lzma) into /kaggle/working/src and runs MAIN.py there.  Push with:
  .venv/bin/kaggle kernels push -p work/inv75/kg/SLUG
"""
import base64
import json
import lzma
import sys
from pathlib import Path

slug, main, files = sys.argv[1], sys.argv[2], sys.argv[3:]
d = Path(__file__).parent / 'kg' / slug
d.mkdir(parents=True, exist_ok=True)
blobs = {Path(f).name: base64.b64encode(lzma.compress(Path(f).read_bytes())).decode() for f in [main] + files}
code = f'''import base64, lzma, os, subprocess, sys
from pathlib import Path
SRC = Path('/kaggle/working/src'); SRC.mkdir(parents=True, exist_ok=True)
BLOBS = {json.dumps(blobs)}
for k, v in BLOBS.items():
    (SRC / k).write_bytes(lzma.decompress(base64.b64decode(v)))
os.chdir(SRC)
r = subprocess.run([sys.executable, '-u', {json.dumps(Path(main).name)}], cwd=SRC)
for k in BLOBS:
    if not k.endswith('.npz'):
        try: (SRC / k).unlink()
        except Exception: pass
sys.exit(r.returncode)
'''
(d / 'run.py').write_text(code)
meta = {"id": f"sajid0559/{slug}", "title": slug.replace('-', ' '), "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": False, "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
        "model_sources": []}
(d / 'kernel-metadata.json').write_text(json.dumps(meta, indent=1))
print('built', d, sum(len(v) for v in blobs.values()), 'bytes of blobs')
