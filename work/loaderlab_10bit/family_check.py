# Modified 2026 for parameterized address layouts: new test helper (not part of the original source).
"""Run the OFFICIAL family function on a complete 15-circuit loader family.

Imports (read-only) the competition's dfthcsos verifier and calls
scoreinfra.circuits.recover_words_from_circuits on all 15 circuits together: register-layout
consistency across circuits, selection width ceil(log2 A), forward chaining from zero words,
the zero padding words beyond angle 74, reverse chaining back to zero, phase/selection/workspace
checks after every circuit, 64 shots per address with seeded random HMR outcomes.  The loaded
words must equal the table.  Then the cost pieces the verifier derives from the circuits
(verify.angles_costs) and, for a trimmed shape (8,B,44) with A = 8B + 76, the heuristic part and
Q_total (verify.resource_costs formulae).

usage: family_check.py <dir with angle_k_{0..14}.kmx|kmb> <npz|npy> [rows] [--seed S]
"""
import sys, json, time
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
VERROOT = Path('/home/sajid/Work/google_quantum_ai/data/verifiers')
sys.path.insert(0, str(VERROOT))
sys.path.insert(0, str(VERROOT / 'dfthcsos'))
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/data/kickmix')
from dfthcsos.scoreinfra import circuits as OC
from dfthcsos import verify as V


def load_family(d):
    d = Path(d); out = []
    for k in range(15):
        for ext in ('kmx', 'kmb'):
            p = d / f'angle_k_{k}.{ext}'
            if p.exists(): out.append(OC.read_circuit(p)); break
        else:
            raise FileNotFoundError(d / f'angle_k_{k}.kmx')
    return tuple(out)


def check_family(d, words, seed=20261116, shape=None):
    words = np.asarray(words, dtype=np.int64); A = len(words)
    circuits = load_family(d)
    t = time.time()
    got, layout, toffoli = OC.recover_words_from_circuits(circuits, num_vectors=A, num_angles=words.shape[1], seed=seed)
    sim_s = time.time() - t
    assert np.array_equal(got, words), f'family loads wrong words on {int((got != words).any(1).sum())} rows'
    ang = V.angles_costs(circuits, toffoli)
    per = [{'k': k, 'num_qubits': int(c.num_qubits), 'static_toffoli': int(c.operation_statistics().num_toffoli_like)}
           for k, c in enumerate(circuits)]
    res = {'status': 'PASS', 'num_vectors': A, 'selection_qubits': len(layout.selection), 'seed': seed,
           'simulate_seconds': round(sim_s, 1), 'angles': ang, 'per_circuit': per,
           'static_toffoli_per_pass': sum(p['static_toffoli'] for p in per),
           'max_qubits': max(p['num_qubits'] for p in per), 'within_128_cap': max(p['num_qubits'] for p in per) <= V.QUBIT_CAP}
    if shape is None and (A - 76) % 8 == 0:
        shape = (8, (A - 76) // 8, 44)
    if shape is not None:
        R, B, C = shape
        h = V.heuristic_costs(76, R, B, C, 8)
        persistent = h['persistent_qubits'] + ang['persistent_qubits']
        temporary = max(h['temporary_qubits'], ang['temporary_qubits'])
        res['shape'] = list(shape)
        res['heuristic'] = {k: h[k] for k in ('outer_state_prep_toffoli', 'inner_state_prep_toffoli', 'givens_rotations_toffoli',
                                               'persistent_qubits', 'temporary_qubits', 'toffoli')}
        res['T_total'] = ang['toffoli'] + h['toffoli']
        res['Q_total'] = persistent + temporary
        res['loader_width_binds_Q'] = ang['temporary_qubits'] > h['temporary_qubits']
    return res


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    seed = 20261116
    if '--seed' in sys.argv: seed = int(sys.argv[sys.argv.index('--seed') + 1]); args.remove(str(seed))
    z = np.load(args[1]); W = z if isinstance(z, np.ndarray) else z['angle_words']
    if len(args) > 2: W = W[:int(args[2])]
    print(json.dumps(check_family(args[0], W, seed=seed), indent=1))
