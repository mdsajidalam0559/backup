import sys, io, hashlib, kickmix as km
for p in sys.argv[1:]:
    c = km.Circuit.from_file(p); b = io.BytesIO(); c.to_file(b, format='kmb'); v = b.getvalue()
    raw = open(p, 'rb').read()
    print(p, 'canonical sha', hashlib.sha256(v).hexdigest(), 'raw==canonical', v == raw, 'qubits', c.num_qubits, 'stats', c.operation_statistics().num_toffoli_like)
