"""Automated edit search on the 46-qubit invsqrt circuit with Syed's exact pipeline as the judge.

Each candidate = the base .kmx with one edit. Evaluation: compile (kmx_to_kmb.py, exact expected cost model) ->
sample-mode proof (fast pre-screen) -> full text-mode proof (all 3,133,452 x, all HMR transcripts, exact phase).
A candidate is accepted only if the full proof passes and the modelled cost is strictly lower than the base.

Move class "single": for every Toffoli-like line, try deleting it or downgrading it to a Clifford gate.

Usage: python tools/invsqrt_search.py BASE.kmx OUTDIR [--workers 10] [--limit N]
Run with bin/py313 (the pipeline needs CPython 3.13 + the competition kickmix.so).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TREE = next((ROOT / 'work').glob('invsqrt_build.*/tree'))
PY = str(ROOT / 'bin' / 'py313')


def run(args, cwd):
    return subprocess.run([PY, 'tools/macrun.py', *args], cwd=cwd, capture_output=True, text=True)


def evaluate(text: str, tag: str, workdir: Path, full: bool = True) -> dict:
    d = workdir / tag
    d.mkdir(parents=True, exist_ok=True)
    (d / 'c.kmx').write_text(text)
    r = run(['tools/kmx_to_kmb.py', str(d / 'c.kmx'), '--out', str(d / 'c.kmb')], TREE)
    if r.returncode or not (d / 'c.build.json').exists():
        return {'tag': tag, 'status': 'compile_fail'}
    cost = json.loads((d / 'c.build.json').read_text())['cost_model']
    out = {'tag': tag, 'cost': cost['modelled_cost'], 'toffoli': cost['toffoli_like'], 'Q': cost['Q'],
           'rotations': cost['generic_rotations']}
    for mode in (('sample', 'text') if full else ('sample',)):
        r = run(['tools/prove_any.py', '--circuit', str(d / 'c.kmb'), '--out', str(d / f'p_{mode}.json'), '--mode', mode], TREE)
        ok = r.returncode == 0 and (d / f'p_{mode}.json').exists() and \
            json.loads((d / f'p_{mode}.json').read_text()).get('status', '').startswith('PASS')
        out[mode] = ok
        if not ok:
            break
    if not out.get('text'):
        shutil.rmtree(d, ignore_errors=True)
    return out


TOFF = re.compile(r'^(CCX|CCZ|CSWAP) (q\d+) (q\d+) (q\d+)(.*)$')


def single_moves(lines):
    for i, l in enumerate(lines):
        m = TOFF.match(l)
        if not m:
            continue
        op, a, b, c, rest = m.groups()
        yield i, 'delete', None
        if op == 'CCX':
            yield i, 'cx_a', f'CX {a} {c}{rest}'
            yield i, 'cx_b', f'CX {b} {c}{rest}'
        elif op == 'CSWAP':
            yield i, 'swap', f'SWAP {b} {c}{rest}'
        elif op == 'CCZ':
            for x, y, n in ((a, b, 'ab'), (a, c, 'ac'), (b, c, 'bc')):
                yield i, f'cz_{n}', f'CZ {x} {y}{rest}'


def worker(args):
    base_lines, i, kind, repl, workdir = args
    lines = list(base_lines)
    if repl is None:
        del lines[i]
    else:
        lines[i] = repl
    return {**evaluate('\n'.join(lines) + '\n', f'L{i}_{kind}', Path(workdir)), 'line': i, 'move': kind}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('base'); ap.add_argument('outdir')
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    out = Path(a.outdir).resolve(); out.mkdir(parents=True, exist_ok=True)
    base_text = Path(a.base).read_text()
    base = evaluate(base_text, 'base', out)
    print('base', json.dumps(base), flush=True)
    assert base.get('text'), 'base circuit does not prove'
    lines = base_text.rstrip('\n').split('\n')
    moves = list(single_moves(lines))
    if a.limit:
        moves = moves[:a.limit]
    print(f'{len(moves)} single-gate moves', flush=True)
    t0 = time.time(); found = []; done = 0
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(worker, (lines, i, k, r, str(out / 'cand'))) for i, k, r in moves]
        for f in as_completed(futs):
            res = f.result(); done += 1
            if res.get('text') and res['cost'] < base['cost'] - 1e-9:
                found.append(res)
                print('ACCEPTABLE', json.dumps(res), flush=True)
            if done % 200 == 0:
                print(f'{done}/{len(moves)} evaluated, {len(found)} improvements ({time.time() - t0:.0f} s)', flush=True)
    (out / 'results.json').write_text(json.dumps({'base': base, 'improvements': found}, indent=1))
    print(f'done: {len(found)} improvements of {len(moves)} moves ({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    main()
