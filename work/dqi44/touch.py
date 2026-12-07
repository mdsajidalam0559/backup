import sys; sys.path.insert(0,'/home/sajid/Work/google_quantum_ai/work/tb_dqi'); import dump
k=dump.opener(sys.argv[1]); a=int(sys.argv[2]); b=int(sys.argv[3]); qs=set(int(x) for x in sys.argv[4].split(','))
d=0
for p,nm,args,c in dump.gen(k,a,b):
    if nm=='PUSH_CONDITION': d+=1
    if nm=='POP_CONDITION': d-=1
    if any(t=='q' and v in qs for t,v in args):
        print(p,'d%d'%d,nm,' '.join(f'{t}{v}' for t,v in args),('if b%d'%c) if c is not None else '')
