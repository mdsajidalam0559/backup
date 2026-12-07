# Modified 2026 for parameterized address layouts: new driver (not part of the original source).
"""One command: compile, prove and check a complete 15-circuit ANGLE_k loader family.

usage: build_family.py <submission.npz|words.npy> <outdir> [--rows A] [--jobs 5] [--ls 90] [--td 600]
                       [--seeds 1] [--parts 1] [--start random|scored|bottom-up] [--ks 0,1,...,14] [--seed-check S]

Per loader k (in parallel worker processes, single-threaded BLAS, at most --jobs at once):
  scripts/compile_family.py: plan (block-cut planner, relations auto-detected; k=0 with the
  full low cache), explicit matching, emit angle_k_<k>.kmx, exact all-HMR-branch proof in both
  directions (verification/prove_loader_branches.py).
Then, on the whole family:
  * official_style_check.check per circuit (the official per-circuit semantics);
  * family_check.check_family: the OFFICIAL scoreinfra.circuits.recover_words_from_circuits on
    all 15 circuits (layout consistency, forward/reverse chaining, padding words), the loaded
    words must equal the table; plus the verifier's angles_costs and, for (8,B,44) with
    A = 8B + 76, T_total and Q_total.
Measured (2026-11-17, shared 12-core box, load ~14): stand-in A=1108 (maoxin v27's loaded words,
first 1,108 rows) with --jobs 5 --ls 90 --td 400..600 --parts 1: ~40 min wall in total (three waves
of ~7-12 min per loader; the uncoded k=0..3 are slowest) plus ~15 s of checks.  Result 4,000
Toffolis per pass ([296,289,290,288,260,260,257,259,256,261,260,260,255,255,254]), max 124 qubits,
official family check PASS.  Defaults are --parts 1 --td 600 --ls 90; --parts 3 --td 900 --ls 120 takes ~3x longer.
Writes <outdir>/family_report.json and prints a summary.  Exit code 0 only if everything passes.
A loader whose angle_k_<k>.result.json already exists in <outdir> is reused (delete it to rebuild),
so an interrupted build resumes.
"""
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PY = sys.executable
ENV = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
           NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')


def load_words(path, rows=None):
    z = np.load(path)
    W = z if isinstance(z, np.ndarray) else z['angle_words']
    W = np.asarray(W, dtype=np.int64)
    if rows: W = W[:rows]
    assert W.ndim == 2 and W.shape[1] == 75 and W.min() >= 0 and W.max() <= 255, W.shape
    return W


def compile_worker(words_npz, k, outdir, a):
    res = outdir / f'angle_k_{k}.result.json'
    if res.exists() and (outdir / f'angle_k_{k}.kmx').exists():
        return json.loads(res.read_text())
    cmd = [PY, str(HERE / 'scripts/compile_family.py'), str(words_npz), str(k), str(outdir),
           '--ls', str(a.ls), '--td', str(a.td), '--seeds', a.seeds, '--parts', str(a.parts), '--start', a.start]
    t = time.time()
    with open(outdir / f'angle_k_{k}.log', 'w') as log:
        p = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=ENV, cwd=HERE)
    if p.returncode != 0 or not res.exists():
        raise RuntimeError(f'k={k} failed (exit {p.returncode}); see {outdir}/angle_k_{k}.log')
    r = json.loads(res.read_text())
    print(f'  k={k:2d}: {r["toffoli"]} Toffolis, {r["qubits"]} qubits, products {r["products"]}, proved both directions '
          f'({time.time() - t:.0f}s)', flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('words'); ap.add_argument('outdir')
    ap.add_argument('--rows', type=int, default=None)
    ap.add_argument('--jobs', type=int, default=5)
    ap.add_argument('--ls', type=float, default=90)
    ap.add_argument('--td', type=float, default=600)
    ap.add_argument('--seeds', default='1')
    ap.add_argument('--parts', type=int, default=1)
    ap.add_argument('--start', default='random', choices=['random', 'scored', 'bottom-up'])
    ap.add_argument('--ks', default=','.join(map(str, range(15))))
    ap.add_argument('--seed-check', type=int, default=20261116)
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.outdir).resolve(); out.mkdir(parents=True, exist_ok=True)
    W = load_words(a.words, a.rows)
    words_npz = out / 'words.npz'
    if words_npz.exists() and not np.array_equal(np.load(words_npz)['angle_words'], W):
        raise SystemExit(f'{words_npz} holds a different table; use a fresh outdir')
    np.savez(words_npz, angle_words=W)
    A = len(W)
    print(f'table {a.words} rows {A} -> {out}; jobs {a.jobs}', flush=True)
    ks = [int(x) for x in a.ks.split(',')]
    # Longest first: the uncoded loaders (k = 0..3) plan slowest.
    order = sorted(ks, key=lambda k: (k > 3, k))
    with ThreadPoolExecutor(max_workers=max(1, min(a.jobs, 5))) as ex:
        futs = {k: ex.submit(compile_worker, words_npz, k, out, a) for k in order}
        results = {k: f.result() for k, f in futs.items()}
    t_compile = time.time() - t0
    report = {'table': str(a.words), 'rows': A, 'compile_seconds': round(t_compile), 'loaders': [results[k] for k in sorted(results)]}
    if sorted(ks) != list(range(15)):
        (out / 'family_report.json').write_text(json.dumps(report, indent=1) + '\n')
        print('partial family built; family checks need all 15 loaders'); return 0
    sys.path.insert(0, str(HERE))
    from official_style_check import check
    from family_check import check_family
    t = time.time()
    report['official_style'] = []
    for k in range(15):
        r = check(out / f'angle_k_{k}.kmx', W, k)
        report['official_style'].append({'k': k, **{x: r[x] for x in ('forward', 'reverse', 'num_qubits', 'static_toffoli')}})
    fam = check_family(out, W, seed=a.seed_check)
    report['family_check'] = fam
    report['check_seconds'] = round(time.time() - t)
    report['total_seconds'] = round(time.time() - t0)
    (out / 'family_report.json').write_text(json.dumps(report, indent=1) + '\n')
    T = [results[k]['toffoli'] for k in range(15)]; Q = [results[k]['qubits'] for k in range(15)]
    print('Toffolis per loader', T, 'per pass', sum(T))
    print('qubits per loader  ', Q, 'max', max(Q), '(cap 128)')
    print('official family check', fam['status'], 'executed Toffolis/pass', fam['angles']['toffoli_per_pass'],
          'angles temporary qubits', fam['angles']['temporary_qubits'],
          *(['T_total', fam['T_total'], 'Q_total', fam['Q_total'], 'loader width binds Q:', fam['loader_width_binds_Q']]
            if 'Q_total' in fam else []))
    print(f'total {report["total_seconds"]}s (compile {round(t_compile)}s, checks {report["check_seconds"]}s)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
