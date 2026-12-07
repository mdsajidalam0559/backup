"""build a self-contained private Kaggle script running toy jobs.
python kg/build_toy.py NAME JOBFILE   (JOBFILE: python literal list of job dicts)
job dict: {'kind':'greedy'|'sat', 'dims':(e,d,h), 'T':'random'|'planted', 'seed':int, 'Np':int (planted),
           'N':int (sat), 'phi':bool, 'tlimit':sec, 'chart':int}"""
import sys, os, json, ast
H = os.path.dirname(os.path.abspath(__file__))
name, jobfile = sys.argv[1], sys.argv[2]
jobs = eval(open(jobfile).read())
toy = open(f'{H}/../toy.py').read()
main = '''
import subprocess, sys, json, time, multiprocessing as mp
try:
    import pycryptosat
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pycryptosat'], check=False)
JOBS = %r
def make(j):
    e, d, h = j['dims']
    if j['T'] == 'random': return Inst(random_T(e, d, h, j['seed'])), None
    T, pr = planted(e, d, h, j['Np'], j['seed']); return Inst(T), pr
def job(ji):
    j = JOBS[ji]; t = time.time(); I, pr = make(j); r = dict(j, i=ji, dimC=I.dimC)
    try:
        if j['kind'] == 'greedy':
            st = greedy(I, j.get('gseed', j['seed'])); r.update(N=len(st.prods), ok=bool(check(I, st.prods)))
        else:
            S, dec, nv = ks_model(I, j['N'], seed=j.get('chart', 0), phi=j.get('phi', True), tlimit=j['tlimit'],
                                  cover=j.get('cover', True))
            res, sol = S.solve()
            r.update(vars=nv, res=res)
            if res:
                P = dec(sol); r.update(valid=bool(check_cover(I, P)), indep=bool(check(I, P)))
    except Exception as ex:
        r['err'] = repr(ex)
    r['sec'] = round(time.time() - t, 1)
    with open('/kaggle/working/res.jsonl', 'a') as f: f.write(json.dumps(r, default=str) + '\\n')
    return r
if __name__ == '__main__':
    import pycryptosat
    with mp.Pool(4) as p:
        for r in p.imap_unordered(job, range(len(JOBS))): print(json.dumps(r, default=str), flush=True)
''' % (jobs,)
os.makedirs(f'{H}/{name}', exist_ok=True)
open(f'{H}/{name}/run.py', 'w').write(toy.replace("if __name__ == '__main__':\n    pass", "") + main)
json.dump({"id": f"sajid0559/gfs6-{name}", "title": "gfs6-" + name, "code_file": "run.py", "language": "python",
           "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
           "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
           "model_sources": []}, open(f'{H}/{name}/kernel-metadata.json', 'w'), indent=1)
print('built', name, len(jobs), 'jobs')
