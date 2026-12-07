"""touch.py A B q1,q2,... [bN,...]: list ops in [A,B) touching the given qubits/bits."""
import sys, dump
import os; k = dump.opener(os.environ.get('KMB', '../tb_bundle/final/dqi.kmb'))
want = set(sys.argv[3].split(','))
for r in dump.gen(k, int(sys.argv[1]), int(sys.argv[2])):
    p, name, args, c = r
    toks = {f'{t}{v}' for t, v in args}
    if c is not None: toks.add(f'b{c}')
    if toks & want: print(dump.fmt(*r))
