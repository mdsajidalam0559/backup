"""Op-index ranges of tonylica's DQI stages (lines emitted per stage; registers file has no ops)."""
import json, lzma, sys, io
D = '/home/sajid/Work/google_quantum_ai/external/tonylica_gen/unz/dqi'
sys.path.insert(0, D); sys.dont_write_bytecode = True
from arithmetic import emit_product
from selector import Classical, emit_lambda_phase, emit_selector, gauges
from pathlib import Path
class Cnt:
    def __init__(s): s.n = 0; s.t = 0
    def write(s, b): s.n += b.count(b'\n'); s.t += b.count(b'\nCC') + b.count(b'\nCSWAP')
    def writelines(s, L):
        for x in L: s.write(x)
def native(name, c):
    with lzma.open(Path(D) / name, 'rb') as f:
        while True:
            blk = f.read(1 << 22)
            if not blk: break
            c.write(blk)
pos = 0
for st in json.loads((Path(D) / 'stages.json').read_text()):
    items = []
    if 'field' in st:
        for part in st['d16']:
            items.append((f"field{st['field']}:" + (part.get('kmx') or part.get('product')).split('/')[-1], part))
    else:
        items.append((st.get('kmx') or st.get('generate'), st))
    for name, part in items:
        c = Cnt()
        if 'product' in part: emit_product(c, Path(D) / part['product'])
        elif 'kmx' in part: native(part['kmx'], c)
        elif part['generate'] == 'lambda_selector': emit_selector(c)
        elif part['generate'] == 'lambda_phase': emit_lambda_phase(c)
        elif part['generate'] == 'restore_gauges': gauges(Classical(c), restore=True)
        n = c.n
        if name.endswith('registers.kmx.xz'): n = 0
        print(f'{pos:10d} {pos+n:10d} {n:10d} {name}', flush=True)
        pos += n
print('total', pos)
