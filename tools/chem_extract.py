"""Extract the decoded state of a dfthcsos submission for offline chemistry experiments.

Simulates the ANGLE_k circuits once (official code path), then saves to OUT/state.npz:
angle_words, tree_edges, brot, J, w (R,B,C), W (R,C), S, beta_1, ecore, electrons, energy_upper,
the decoded vectors, metrics and resources. Also caches the reference integrals once in
OUT/../ref_oei.npy and OUT/../ref_tei_f32.npy (float32, as the verifier stores them).

Usage: python tools/chem_extract.py SUBMISSION_DIR OUT_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'data' / 'verifiers'))

from dfthcsos import verify as V  # noqa: E402
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors  # noqa: E402


def main() -> None:
    sub, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    edges = V.load_tree_edges(None, sub)
    inputs = V.load_inputs(sub / V.SUBMISSION_FILE)
    res = V.evaluate_circuits(inputs, V.load_circuits(str(sub)), edges)
    words, brot = res['angle_words'], res['brot']
    vectors = reconstruct_u_vectors(words / 2.0 ** (brot - 1), edges)
    ref = inputs.ref
    np.savez(out / 'state.npz', angle_words=words, tree_edges=edges, brot=brot, J=res['batch_size'],
             w=inputs.w, W=inputs.W, S=inputs.S, beta_1=inputs.beta_1, ecore=ref['ecore'],
             electrons=ref['electrons'], energy_upper=inputs.energy_upper, vectors=vectors)
    (out / 'metrics.json').write_text(json.dumps({'score': float(res['score']), 'metrics': res['metrics'],
                                                  'resources': res['resources']}, indent=2, default=float))
    refdir = out.parent
    if not (refdir / 'ref_tei_f32.npy').exists():
        np.save(refdir / 'ref_oei.npy', np.asarray(ref['oei'], dtype=np.float64))
        np.save(refdir / 'ref_tei_f32.npy', np.asarray(ref['tei'], dtype=np.float32))
    print(json.dumps({'score': float(res['score']), **{k: res['metrics'][k] for k in res['metrics']}},
                     default=float, indent=1))


if __name__ == '__main__':
    main()
