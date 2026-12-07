import sys, os, hashlib, glob
import kickmix as km
ROOT="/home/sajid/Work/google_quantum_ai"
dirs=set()
for p in glob.glob(f"{ROOT}/external/**/angle_k_0.kmb", recursive=True)+glob.glob(f"{ROOT}/work/**/angle_k_0.kmb", recursive=True):
    dirs.add(os.path.dirname(p))
rows=[]
for d in sorted(dirs):
    try:
        cnt=[];hs=[]
        for k in range(15):
            f=f"{d}/angle_k_{k}.kmb"
            b=open(f,'rb').read(); hs.append(hashlib.sha256(b).hexdigest()[:6])
            c=km.Circuit.from_file(f); cnt.append(int(c.operation_statistics().num_toffoli_like))
        rows.append((sum(cnt),d,cnt,hs))
    except Exception as e:
        print("ERR",d,e)
rows.sort()
for s,d,c,h in rows:
    print(s, d.replace(ROOT+'/',''))
    print('   ', ' '.join(f"{x}:{y}" for x,y in zip(c,h)))
