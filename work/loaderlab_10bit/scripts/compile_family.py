# Copyright 2026 Syed Asad Ali. Apache-2.0. Credits: Opus and Astra.
# Modified 2026 for parameterized address layouts (see compiler/layout.py).
# New file (2026): a family-capable variant of compile_loaders.compile_one.  Differences:
#  * the payload relations used as forced cuts are detected from the target instead of being
#    assumed (compile_one asserts on uncoded batches such as k = 0..3 of the public tables);
#  * k = 0 is planned like any other loader and emitted with compiler/emit_k0_full.py (all 15
#    low monomials live; fits whenever NHIGH <= 74, i.e. every trimmed (8,B<=138,44) table);
#  * several screened partitions and seeds, keeping the best plan;
#  * an optional scored top-down start (planner_plus.top_down_scored).
"""Plan, match, emit and prove one loader of a family (any k, any address count)."""
import sys, time, json, random
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'compiler'))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'verification'))
from planner import BlockPlan, complete_words, REL_LSB, REL_P1, cross_tensor, NDIM, NOUT, local_search, top_down
from compile_loaders import screen_parts
from extract_matching import matching
from prove_loader_branches import prove_one
import layout as _layout


def valid_relations(target, rels=None):
    """Payload functionals g (35-bit) that annihilate every nonlinear low coordinate of every
    high slice: exactly the relations planner.forced() may impose on nonlinear coordinates."""
    rels = REL_LSB + [REL_P1] if rels is None else rels
    M = (1 << NOUT) - 1
    out = []
    for g in rels:
        ok = True
        for x in target[1:]:
            for m in range(15):
                if (m + 1) & m and bin(((x >> (NOUT * m)) & M) & g).count('1') & 1:
                    ok = False; break
            if not ok: break
        if ok: out.append(g)
    return out


def plan_one(Wc, k, ls_seconds=120, td_seconds=900, seeds=(1,), n_parts=3, verbose=True, start='random'):
    target = cross_tensor(Wc, k)
    rels = valid_relations(target)
    cand_parts = screen_parts(target, rels, n=150, keep=n_parts)
    best = None
    for pts in cand_parts:
        bp = BlockPlan(target, pts, rels, per_coord=True)
        bound = (NDIM - sum(len(f) for f in bp.full)) // 2
        if verbose:
            print(f'k{k} parts {pts} F {[len(f) for f in bp.F]} full {[len(f) for f in bp.full]} (product bound {bound})', flush=True)
        for seed in seeds:
            t0 = time.time()
            if start == 'scored':
                from planner_plus import top_down_scored
                c0 = top_down_scored(bp, seed=seed + 5, time_limit=td_seconds, verbose=False)
            elif start == 'bottom-up':
                from planner_plus import bottom_up
                c0 = bottom_up(bp, seed=seed + 5, time_limit=td_seconds, verbose=False)
            else:
                c0 = top_down(bp, seed=seed + 5, trials=40, verbose=False, time_limit=td_seconds)
            if c0 is None:
                continue
            d0, sp0, r0 = bp.check(c0, random.Random(seed + 101))
            if d0 % 2 or sp0 != d0 or r0 != d0:
                if verbose: print(f'   seed {seed}: infeasible start (dim {d0} span {sp0} rank {r0})', flush=True)
                continue
            bp.best = c0
            c1 = local_search(bp, c0, seconds=ls_seconds, seed=seed + 11, verbose=False)
            sc = sum(map(len, c1))
            if verbose:
                print(f'   seed {seed}: start {sum(map(len, c0))} -> LS {sc} (products {(NDIM - sc) // 2}; '
                      f'{time.time() - t0:.0f}s)', flush=True)
            if best is None or sc > best[0]:
                best = (sc, c1, pts, rels)
    return best


def finish(W, Wc, k, best, outdir):
    from emit_plan import emit
    from emit_k0_full import emit as emit_k0
    _, cuts, parts, rels = best
    s = {'k': k, 'parts': parts, 'cuts': cuts}
    t = time.time()
    pairs, cert = matching(s)
    s['explicit_products'] = [{'l1': int(p[2]), 'l2': int(p[3]), 'out': int(p[4])} for p in pairs]
    s['explicit_certificate'] = dict(cert, method='own block-cut planner + v18 matching (compile_family)',
                                     relations=[int(r) for r in rels], sum_cuts=sum(map(len, cuts)))
    outdir.mkdir(parents=True, exist_ok=True)
    kmx = outdir / f'angle_k_{k}.kmx'
    rep = (emit_k0 if k == 0 else emit)(s, Wc, kmx)
    proofs = [prove_one(kmx, np.asarray(W, dtype=np.int64), k, rev) for rev in (False, True)]
    s['report'] = rep
    (outdir / f'angle_k_{k}.plan_state.json').write_text(json.dumps(s, indent=1) + '\n')
    return {'k': k, 'products': rep['product_count'], 'toffoli': rep['toffoli_count'], 'qubits': rep['num_qubits'],
            'num_addresses': int(W.shape[0]), 'selection_qubits': rep['selection_qubits'],
            'high_cache': rep['high_cache'], 'low_computes': rep['low_computes'], 'relations': len(rels),
            'sum_cuts': sum(map(len, cuts)), 'proof_toffoli': proofs[0]['toffoli_count'],
            'proofs': [p['direction'] for p in proofs],
            'kmx_sha256': proofs[0]['source_sha256'], 'match_emit_prove_seconds': round(time.time() - t, 1)}


def compile_k(W, k, outdir, **kw):
    W = np.asarray(W)
    Wc = complete_words(W.astype(np.uint8))
    if k == 0:
        from emit_k0_full import fits
        if not fits(len(W)):
            raise ValueError(f'k=0 full-cache emitter needs NHIGH <= 74; A={len(W)} has NHIGH={_layout.for_addresses(len(W)).NHIGH}')
    t = time.time()
    best = plan_one(Wc, k, **kw)
    # Fallbacks so a family build never dies on one loader: the random fast start can run out of
    # time before any perfect pairing (seen on uncoded batches at 1,108 rows with td=400 s).
    td = kw.get('td_seconds', 900); s0 = max(kw.get('seeds', (1,)))
    fallbacks = [dict(kw, seeds=(s0 + 100,), td_seconds=2 * td, start='random', n_parts=1),
                 dict(kw, seeds=(s0 + 200,), td_seconds=td, start='bottom-up', n_parts=1)]
    for fb in fallbacks:
        if best is not None:
            break
        print(f'   no feasible plan; fallback start={fb["start"]} seeds={fb["seeds"]} td={fb["td_seconds"]}', flush=True)
        best = plan_one(Wc, k, **fb)
    if best is None:
        raise RuntimeError(f'no feasible plan for k={k}')
    res = finish(W, Wc, k, best, Path(outdir))
    res['seconds'] = round(time.time() - t, 1)
    return res


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('words', help='npz with angle_words (or .npy)')
    ap.add_argument('k', type=int)
    ap.add_argument('outdir')
    ap.add_argument('--rows', type=int, default=None, help='use only the first ROWS rows (stand-in tables)')
    ap.add_argument('--ls', type=float, default=120)
    ap.add_argument('--td', type=float, default=900)
    ap.add_argument('--seeds', default='1')
    ap.add_argument('--parts', type=int, default=3)
    ap.add_argument('--start', default='random', choices=['random', 'scored', 'bottom-up'])
    a = ap.parse_args()
    z = np.load(a.words)
    W = z if isinstance(z, np.ndarray) else z['angle_words']
    if a.rows: W = W[:a.rows]
    r = compile_k(W, a.k, a.outdir, ls_seconds=a.ls, td_seconds=a.td,
                  seeds=tuple(int(x) for x in a.seeds.split(',')), n_parts=a.parts, start=a.start)
    print('COMPILED', json.dumps(r), flush=True)
    Path(a.outdir, f'angle_k_{a.k}.result.json').write_text(json.dumps(r, indent=1) + '\n')
