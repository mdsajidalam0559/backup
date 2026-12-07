#!/usr/bin/env python3
"""windows.py -- structural stats: for each Toffoli-class op, what touches its target next."""
import sys
from collections import Counter

import sim


def reads_writes(op):
    n, q = op[0], op[1]
    if n == 'CX':
        return {q[0]}, {q[1]}
    if n == 'X':
        return set(), {q[0]}
    if n == 'CCX':
        return {q[0], q[1]}, {q[2]}
    if n in ('CZ', 'Z', 'CCZ', 'Z_POW'):
        return set(q), set()
    if n in ('CSWAP', 'SWAP'):
        return set(q), set(q)
    if n in ('HMR', 'R'):
        return set(q), set(q)
    return set(), set()


def main():
    hdr, ops = sim.parse(sys.argv[1])
    stats = Counter()
    for i, op in enumerate(ops):
        if op[0] != 'CCX':
            continue
        t = op[1][2]
        nxt = None
        nw = 0
        for j in range(i + 1, len(ops)):
            r, w = reads_writes(ops[j])
            if t in r:
                nxt = ops[j][0] + ('/ctl' if ops[j][0] in ('CX', 'CCX', 'CSWAP') and ops[j][1].index(t) < len(ops[j][1]) - 1 else '')
                if ops[j][0] == 'CSWAP':
                    nxt = 'CSWAP'
                break
            if t in w:
                nw += 1
                if ops[j][0] == 'CCX':
                    stats['ccx-ccx same target window'] += 1
                    print('pair window', i, sim.op_text(op), '->', j, sim.op_text(ops[j]))
        stats['next read: %s' % nxt] += 1
        if nxt == 'HMR':
            print('dead-before-HMR', i, sim.op_text(op))
    for k, v in sorted(stats.items()):
        print(k, v)


if __name__ == '__main__':
    main()
