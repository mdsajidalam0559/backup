"""build a self-contained Kaggle GPU script: build_gpu.py NAME driver.py [datafiles...] ; embeds gf.py, isdk.py, isdk.c, data"""
import sys, os, base64, json
H = '/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/solver'
name, driver = sys.argv[1], sys.argv[2]; datas = sys.argv[3:]
files = {f: base64.b64encode(open(f'{H}/{f}', 'rb').read()).decode() for f in ['gf.py', 'isdk.py', 'isdk.c', 'isd2.py', 'isd2.c', 'k14slim.py'] + datas}
boot = f'''import base64, os, sys
FILES = {json.dumps(files)}
os.makedirs('/kaggle/working/w', exist_ok=True)
for k, v in FILES.items(): open('/kaggle/working/w/' + k, 'wb').write(base64.b64decode(v))
sys.path.insert(0, '/kaggle/working/w'); os.chdir('/kaggle/working/w')
'''
os.makedirs(f'{H}/kg/{name}', exist_ok=True)
open(f'{H}/kg/{name}/run.py', 'w').write(boot + open(f'{H}/{driver}').read())
gpu = os.environ.get('GPU', '1') == '1'
json.dump({"id": f"sajid0559/{name}", "title": name, "code_file": "run.py", "language": "python", "kernel_type": "script",
           "is_private": True, "enable_gpu": gpu, "enable_tpu": False, "enable_internet": False, "dataset_sources": [],
           "competition_sources": [], "kernel_sources": [], "model_sources": []}, open(f'{H}/kg/{name}/kernel-metadata.json', 'w'), indent=1)
print('built', name, 'gpu', gpu)
