# Decode goodpjw2008 v18 packed loader descriptions (Apache-2.0, notebook "QCC | Shorter Chemistry Loaders | LB 33.24213")
# into s7/gp_desc.pkl : {k: dict(early, cols, ands, B, U, V, M, R)} and window loaders {k: bytes}
import base64, zlib, hashlib, pickle, numpy as np, re, sys
src = open('/home/sajid/Work/google_quantum_ai/work/loader_attack/s7/nb/cell5.py').read()
i = src.index("PACK = r'''") + len("PACK = r'''"); j = src.index("'''", i)
blob = base64.b85decode(src[i:j].replace('\n', ''))
assert hashlib.sha256(blob).hexdigest() == '0d596bc324ddcd789328536ba5763cdc6ca2dfc6cf78d4da594823855c0db4d7'
KS = [[2, 132, 16, 7, 14], [3, 130, 0, 7, 14], [4, 131, 0, 3, 7], [6, 131, 0, 4, 11], [8, 124, 0, 11, 4], [9, 130, 0, 13, 7], [10, 131, 0, 7, 6], [12, 130, 0, 6, 8], [13, 125, 0, 11, 3], [14, 125, 0, 6, 9]]
BS = [[5, 21000], [7, 20921], [11, 21078]]
pos = 0; L = {}
def take(shape):
    global pos
    n = int(np.prod(shape)); a = np.frombuffer(blob[pos:pos + n], np.uint8).reshape(shape); pos += n; return a
for k, nP, early, c1, c2 in KS:
    nf, nm = (100, 9) if early else (99, 8)
    L[k] = dict(early=early, cols=(c1, c2), ands=take((68, 6)).copy(), B=np.unpackbits(take((nm, 10)), axis=1)[:, :77], U=np.unpackbits(take((nP, 13)), axis=1)[:, :nf], V=np.unpackbits(take((nP, 13)), axis=1)[:, :nf],
                M=np.unpackbits(take((nP, 4)), axis=1)[:, :30], R=np.unpackbits(take((30, 13)), axis=1)[:, :nf])
for k, n in BS: L[k] = zlib.decompress(bytes(take((n,))))
assert pos == len(blob)
pickle.dump(L, open('gp_desc.pkl', 'wb'))
for k in sorted(L):
    if isinstance(L[k], bytes): print(k, 'window', len(L[k]))
    else: print(k, 'early', L[k]['early'], 'cols', L[k]['cols'], 'nP', len(L[k]['U']), 82 + len(L[k]['U']) + (1 if L[k]['early'] else 0))
