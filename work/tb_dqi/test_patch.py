import dump, kmbpatch, hashlib, sys
k = dump.opener()
rngs = [(69590550, 69590648), (72456436, 72456620)]
patches = [(a, b, [(nm, args, c) for p, nm, args, c in dump.gen(k, a, b)]) for a, b in rngs]
kmbpatch.patch('../tb_bundle/final/dqi.kmb', 'data/identity_patch.kmb', patches)
