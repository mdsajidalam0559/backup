# Decode goodpjw2008 v30 packed loader descriptions (Apache-2.0, "QCC | Shorter Chemistry Loaders | LB 33.28904") -> gp30_desc.pkl
import base64, zlib, hashlib, pickle, numpy as np
src = open('/home/sajid/Work/google_quantum_ai/work/word_descent/nb30/cell05.py').read()
i = src.index("PACK = r'''") + len("PACK = r'''"); j = src.index("'''", i)
blob = base64.b85decode(src[i:j].replace('\n', ''))
assert hashlib.sha256(blob).hexdigest() == '5a334e944853f175dd025ef4a47c959e35a4aa27abc2503aec03008ed4e7aee5'
KS = [[2, 131, 0, 5, 13], [3, 130, 0, 7, 3], [4, 130, 0, 3, 7], [6, 131, 0, 4, 11], [8, 123, 0, 11, 4], [9, 130, 0, 13, 7], [10, 130, 0, 7, 6], [12, 127, 0, 6, 8], [13, 124, 0, 11, 3], [14, 123, 0, 6, 9]]
BS = [[1, 20881], [5, 20780], [7, 20978], [11, 20926]]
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
pickle.dump(L, open('/home/sajid/Work/google_quantum_ai/work/word_descent/gp30_desc.pkl', 'wb'))
print('ok', sorted(L))
