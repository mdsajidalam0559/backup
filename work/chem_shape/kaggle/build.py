import sys, json
out, title, secs, jobs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
t = open('run_template.py').read()
t = t.replace('SPLIT_SRC', repr(open('../split/split.py').read())).replace('JOBSECS', secs).replace('JOBLIST', jobs)
open(f'{out}/run.py', 'w').write(t)
slug = title.lower().replace(' ', '-')
json.dump({"id": f"afshanperween/{slug}", "title": title, "code_file": "run.py", "language": "python",
           "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
           "dataset_sources": ["afshanperween/qcc-chem7-fit-inputs"], "competition_sources": [],
           "kernel_sources": ["afshanperween/qcc-chem7-fit"], "model_sources": []}, open(f'{out}/kernel-metadata.json', 'w'), indent=1)
