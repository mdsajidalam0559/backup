"""Fast invsqrt check: the official verifier's checks and cost, with fewer shots per x.

Every x in [1, max_x] is still simulated, so the phase check and the cost are exact; only the
coverage of random HMR/R outcomes is thinner than the official 64 shots per x. Use the official
verifier (64 shots) before submitting.

Usage: python tools/quick_invsqrt.py circuit.kmb [--shots-per-x 1] [--max-workers N]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'data' / 'verifiers'))

import kickmix as km  # noqa: E402
from invsqrt import verify_submission_invsqrt as v  # noqa: E402

# max_x = 3,133,452 = 2^2 * 3 * 7^2 * 73^2 = 1022 * 3066, so a batch of 1022 fits any shots_per_x.
BATCH = 1022


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('circuit')
    p.add_argument('--shots-per-x', type=int, default=1)
    p.add_argument('--max-workers', type=int, default=None)
    p.add_argument('--salt', default='')
    a = p.parse_args()
    spec = v.ProblemSpecInvSqrt.for_n_p(10, shots_per_x=a.shots_per_x)
    t0 = time.time()
    circuit = km.Circuit.from_file(a.circuit, format='auto')
    try:
        r = v.verify(circuit, spec, salt=a.salt, batch_size=BATCH, max_workers=a.max_workers)
    except (AssertionError, ValueError, RuntimeError) as ex:
        print(json.dumps({'status': 'FAIL', 'error': str(ex), 'seconds': round(time.time() - t0, 1)}, indent=2))
        sys.exit(1)
    r['seconds'] = round(time.time() - t0, 1)
    r['ratio_vs_reference'] = 2076774.233715282 / r['score']
    print(json.dumps(r, indent=2))


if __name__ == '__main__':
    main()
