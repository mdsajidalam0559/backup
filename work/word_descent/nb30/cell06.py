# --- invsqrt: maoxin123's 37-qubit circuit 75e43352 (their notebook "QCC 33.287 | 37-qubit invsqrt at 60,774", version 5) ---
# Used unchanged.  maoxin123 built it from scratch (shift normalisation, a short square root, two correction divisions, a
# higher-order stage, the main divider, an endpoint router into 33 Z rotations).  Here we only count what is in the file;
# the verifier cell below measures it.  Up to version 27 this notebook used prvsiyan's variant 6b592145 of bb676b95.
from collections import Counter
inv_c = km.Circuit.from_file(f'{SUB}/invsqrt.kmb', 'kmb'); buf = io.BytesIO(); inv_c.to_file(buf, format='kmx')
inv_lines = [l for l in buf.getvalue().decode().splitlines() if l and not l.startswith(('APPEND_TO_REGISTER', 'REGISTER'))]
gates = Counter(l.split()[0] for l in inv_lines)
qubits = {int(t[1:]) for l in inv_lines for t in l.split()[1:] if t.startswith('q') and t[1:].isdigit()}
print(f"invsqrt {shab(open(f'{SUB}/invsqrt.kmb', 'rb').read())[:8]}: {len(inv_lines):,} operations on {len(qubits)} qubits (q0 to q{max(qubits)})")
print('   ' + ', '.join(f'{g} {n:,}' for g, n in gates.most_common(12)))
PREV_INV = dict(file='6b592145', cost=60927.5479, tof=1406.3116, t=5.5001)      # measured by the official verifier in version 27
print(f"version 27 used prvsiyan's 6b592145: cost {PREV_INV['cost']:,.2f}, {PREV_INV['tof']:.4f} Toffolis and {PREV_INV['t']:.4f} T per shot (official verifier)")