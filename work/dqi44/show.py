import sys; sys.path.insert(0,'/home/sajid/Work/google_quantum_ai/work/tb_dqi'); import dump
k=dump.opener(sys.argv[1]); a=int(sys.argv[2]); b=int(sys.argv[3])
for p,nm,args,c in dump.gen(k,a,b):
    print(p,nm,' '.join(f'{t}{v}' for t,v in args),('if b%d'%c) if c is not None else '')
