# Modified 2026 for parameterized address layouts: new test helper (not part of the original source).
"""Simulate ONE emitted loader the way the official recover_words_from_circuits does.

Uses the official module's own register_layout, _check_state and read_kmx (imported read-only
from data/verifiers/dfthcsos/scoreinfra/circuits.py) and repeats its per-circuit steps:
selection width == (num_vectors-1).bit_length(), 64 shots per address with random HMR outcomes,
word registers preloaded with batch k-1 (what reset_between_circuits leaves), then after the
circuit: no phase flip, selection unchanged, workspace clean, every shot holds batch k.
Then the reverse step: from batch k the same circuit must restore batch k-1.

usage: official_style_check.py <kmx> <words.npy|npz> <k> [num_addresses]
"""
import sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
VER = Path('/home/sajid/Work/google_quantum_ai/data/verifiers/dfthcsos')
sys.path.insert(0, str(VER))
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/data/kickmix')  # the competition's kickmix.so (import only)
import kickmix as km
from scoreinfra import circuits as OC

QUBIT_CAP = 128  # verify.py


def check(kmx, words, k, shots=OC.SHOTS_PER_ADDRESS, seed=12345):
    words = np.asarray(words, dtype=np.int64); num_vectors = words.shape[0]
    circuit = OC.read_kmx(kmx)
    OC._reject_rotations((circuit,))
    layout = OC.register_layout((circuit,))
    selection_bits = (num_vectors - 1).bit_length()
    assert len(layout.selection) == selection_bits, (len(layout.selection), selection_bits)
    assert layout.brot == 8 and layout.batch_size == 5
    assert int(circuit.num_qubits) <= QUBIT_CAP, circuit.num_qubits
    sim = km.Simulator(batch_size=num_vectors * shots, debug_print=False, seed=seed, counting_operations=True)
    sim.use_same_registers_as(circuit)
    addresses = np.tile(np.arange(num_vectors, dtype=np.int64), shots)
    address_bits = ((addresses[None, :] >> np.arange(selection_bits)[:, None]) & 1).astype(bool)
    place = np.int64(1) << np.arange(8, dtype=np.int64)

    def batch(b):
        return words[:, 5 * b:5 * b + 5] if b >= 0 else np.zeros((num_vectors, 5), dtype=np.int64)

    def load(b):
        sim.clear_for_shot(); sim.write_across_shots(layout.selection, address_bits)
        tiled = np.tile(batch(b), (shots, 1))
        for j, word in enumerate(layout.words):
            sim.write_across_shots(word, ((tiled[:, j][None, :] >> np.arange(8)[:, None]) & 1).astype(bool))

    def read():
        t = np.stack([place @ sim.read_across_shots(w).astype(np.int64) for w in layout.words], axis=1)
        t = t.reshape(shots, num_vectors, 5)
        assert not np.any(t != t[0]), 'repeated shots of the same address loaded different words'
        return t[0]

    out = {}
    for name, src, dst in (('forward', k - 1, k), ('reverse', k, k - 1)):
        load(src); sim.do(circuit)
        OC._check_state(sim, circuit, layout, address_bits, f'{name} ANGLE_{k}')
        got = read()
        bad = int(np.count_nonzero((got != batch(dst)).any(axis=1)))
        assert bad == 0, (name, 'wrong words on', bad, 'addresses')
        out[name] = f'all {num_vectors} addresses x {shots} shots correct'
    out.update(num_vectors=num_vectors, selection_qubits=len(layout.selection), num_qubits=int(circuit.num_qubits),
               static_toffoli=int(circuit.operation_statistics().num_toffoli_like),
               executed_toffoli_per_shot_per_pass=sim.operation_statistics().num_toffoli_like / (num_vectors * shots * 2))
    return out


if __name__ == '__main__':
    z = np.load(sys.argv[2]); W = z if isinstance(z, np.ndarray) else z['angle_words']
    if len(sys.argv) > 4: W = W[:int(sys.argv[4])]
    print('OFFICIAL_STYLE', check(sys.argv[1], W, int(sys.argv[3])))
