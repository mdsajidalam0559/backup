#!/usr/bin/env python3
"""armscan.py -- (Kaggle) for each op in seeddep.txt: delete + auto-repair MBU fixups (armdel.repair), evaluate on
x in [1,4096] + 8k sample. Output armscan.txt"""
import os, time
import numpy as np
from multiprocessing import Pool
from sim75 import parse, sample_x, op_text
import armdel
h, ops = parse('base.kmx')
XS = np.unique(np.concatenate([np.arange(1, 4097), sample_x(1 << 13, seed=8)]))
IDS = [int(l) for l in open('seeddep.txt')]


def test(i):
    try:
        new, info = armdel.repair(ops, {i}, XS)
        if new is None:
            return i, 'FAIL ' + str(info)
        return i, str(armdel.evaluate(ops, new, XS))
    except Exception as ex:
        return i, 'ERR ' + repr(ex)


if __name__ == '__main__':
    t0 = time.time()
    with open('armscan.txt', 'w') as out, Pool(os.cpu_count()) as p:
        for k, (i, r) in enumerate(p.imap_unordered(test, IDS)):
            line = f'{i} {op_text(ops[i])} :: {r}'
            out.write(line + '\n'); out.flush()
            if 'min_new' in r:
                print(line, flush=True)
            if k % 50 == 0:
                print('progress', k, '%.0fs' % (time.time() - t0), flush=True)
    print('done %.0fs' % (time.time() - t0))
