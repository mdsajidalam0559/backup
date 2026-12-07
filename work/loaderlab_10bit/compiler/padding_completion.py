# Copyright 2026 Syed Asad Ali. Apache-2.0. Credits: Opus and Astra.
# Modified 2026 for parameterized address layouts (see compiler/layout.py).
"""Apply a certified, literal completion of the unused (off-domain) QROM rows.

Only the off-domain suffix is replaceable.  The real table is authenticated
before copying, and an active relaxed-tail search state cannot be emitted.
"""
import hashlib
import numpy as np
import layout as _layout


def apply_padding_completion(state, words):
    if 'tail_projection' in state:
        raise ValueError('Materialize the relaxed-tail search state before emission.')
    completion = state.get('padding_completion')
    if completion is None:
        return words
    if completion.get('version') != 1:
        raise ValueError('Unsupported padding-completion version.')
    source = np.asarray(words)
    first = completion.get('first_unused_address')
    if not isinstance(first, int) or first <= 16:
        raise ValueError('Padding completion must name its first unused address.')
    L = _layout.for_addresses(first)
    width = completion.get('word_width')
    if L.NPAD == 0 or source.ndim != 2 or width != source.shape[1]:
        raise ValueError(f'Padding completion must replace exactly addresses {first} through {L.NSLOTS - 1}.')
    if source.shape != (L.NSLOTS, width) or source.dtype.kind not in 'iu':
        raise ValueError(f'Expected a {L.NSLOTS} by {width} integer source word table.')
    if np.any(source < 0) or np.any(source > 255):
        raise ValueError('Source words must be bytes.')
    source = np.ascontiguousarray(source, dtype=np.uint8)
    prefix_hash = hashlib.sha256(source[:first].tobytes()).hexdigest()
    if prefix_hash != completion.get('real_word_prefix_sha256'):
        raise ValueError('Padding completion belongs to a different real word table.')
    suffix = np.asarray(completion.get('words'))
    if suffix.shape != (L.NPAD, width) or suffix.dtype.kind not in 'iu':
        raise ValueError(f'Expected exactly {L.NPAD} rows of {width} literal integer bytes.')
    if np.any(suffix < 0) or np.any(suffix > 255):
        raise ValueError('Padding completion contains a value outside the byte range.')
    completed = source.copy()
    completed[first:] = suffix.astype(np.uint8)
    if not np.array_equal(completed[:first], source[:first]):
        raise AssertionError('Real-address prefix changed while applying padding.')
    return completed
