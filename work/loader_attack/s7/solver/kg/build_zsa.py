"""build self-contained Kaggle script for zsa runs: build_zsa.py NAME 'job;job;...'  job = Cfile:block:a:seed:secs:T0"""
import sys, os, base64, json
H = '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/solver'
name, jobs = sys.argv[1], sys.argv[2].split(';')
files = sorted(set(j.split(':')[0] for j in jobs))
blobs = {f: base64.b64encode(open(f'{H}/{f}', 'rb').read()).decode() for f in files}
gf = open(f'{H}/gf.py').read()
zsa = open(f'{H}/zsa.py').read()
zsa = zsa.replace("sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/solver')\nfrom gf import rref, nullspace, rank", "")
zsa = zsa.replace("from gf import IncBasis", "")
a = zsa.index("if __name__ == '__main__':"); b = zsa.index("def products_from"); zsa = zsa[:a] + zsa[b:]
main = f'''
import base64, io, json, multiprocessing as mp
BLOBS = {json.dumps(blobs)}
JOBS = {json.dumps(jobs)}
def job(js):
    f, b, a, seed, secs, T0 = js.split(':'); b, a, seed, secs, T0 = int(b), int(a), int(seed), float(secs), float(T0)
    z = np.load(io.BytesIO(base64.b64decode(BLOBS[f]))); C = z[f'C{{b}}']; o = int(z[f'o{{b}}']); l = int(z[f'l{{b}}'])
    tag = f'{{f[:-4]}}_b{{b}}_a{{a}}_s{{seed}}'
    lf = open(f'/kaggle/working/log_{{tag}}.txt', 'w')
    def log(s): lf.write(s + '\\n'); lf.flush()
    best, S = run(C, o, l, a, seed, secs, T0=T0, log=log)
    prods, half, rk, rkall, target = products_from(S, best[2])
    np.save(f'/kaggle/working/G_{{tag}}.npy', best[2])
    r = dict(tag=tag, good=int(best[1]), nprod=len(prods), half=half is not None, rank=rk, rank_all=rkall, target=target)
    log(json.dumps(r)); lf.close(); return r
if __name__ == '__main__':
    with mp.Pool(4) as p:
        with open('/kaggle/working/res.jsonl', 'w') as out:
            for r in p.imap_unordered(job, JOBS): out.write(json.dumps(r) + '\\n'); out.flush(); print(r, flush=True)
'''
os.makedirs(f'{H}/kg/{name}', exist_ok=True)
open(f'{H}/kg/{name}/run.py', 'w').write("import numpy as np, sys, time\n" + gf + "\n" + zsa + "\n" + main)
json.dump({"id": f"sajid0559/{name}", "title": name, "code_file": "run.py", "language": "python", "kernel_type": "script",
           "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": False, "dataset_sources": [],
           "competition_sources": [], "kernel_sources": [], "model_sources": []}, open(f'{H}/kg/{name}/kernel-metadata.json', 'w'), indent=1)
print('built', name)
