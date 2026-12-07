"""Rebuild a ThemBones DQI leaderboard ticket: file A plus one trailing INFO_TAG op 'reroll:<label>'.

Re-implementation of the .kmb layout logic described in the public ThemBones notebook
(danishlynxthembones/gift-from-thembones-vqcc-31-67924, Apache-2.0, team ThemBones; DQI lineage credited there).
The output is accepted only if its SHA-256 equals the published ticket hash.

usage: make_ticket.py FILE_A LABEL EXPECTED_SHA256 OUT
"""
import hashlib
import struct
import sys

MAGIC = bytes.fromhex("d750c7d5c329d326e3cc9f6834f2b8bf")
INFO_TAG = 0x06


def main():
    src, label, want, out = sys.argv[1:5]
    buf = open(src, "rb").read()
    mv = memoryview(buf)
    assert bytes(mv[:16]) == MAGIC, "not a kmb file"
    head = struct.unpack_from("<IIII", mv, 16)
    assert head[0] == 2, "unsupported kmb version"
    counts = list(struct.unpack_from("<9Q", mv, 32))
    packets, pos = [], 104
    while pos < len(mv):
        ptype, plen = struct.unpack_from("<QQ", mv, pos)
        packets.append((ptype, pos + 16, plen))
        pos += 16 + plen
    assert pos == len(mv)
    kinds = [p[0] for p in packets]
    assert kinds.count(1) == 1 and kinds.count(11) == 1, kinds

    tag = ("reroll:" + label).encode()
    _, toff, tlen = next(p for p in packets if p[0] == 11)
    ntag = struct.unpack_from("<Q", mv, toff)[0]
    ends = list(struct.unpack_from(f"<{ntag}Q", mv, toff + 8))
    data = bytes(mv[toff + 8 + 8 * ntag: toff + tlen])
    assert (ends[-1] if ends else 0) == len(data)
    ends.append((ends[-1] if ends else 0) + len(tag))
    tags_payload = struct.pack("<Q", len(ends)) + struct.pack(f"<{len(ends)}Q", *ends) + data + tag
    counts[0] += 1      # operations
    counts[7] += 1      # tags
    counts[8] += len(tag)  # tag bytes

    h = hashlib.sha256()
    with open(out, "wb") as fh:
        def put(b):
            h.update(b)
            fh.write(b)
        put(MAGIC)
        put(struct.pack("<IIII", *head))
        put(struct.pack("<9Q", *counts))
        for ptype, off, plen in packets:
            if ptype == 1:
                put(struct.pack("<QQ", 1, plen + 1))
                put(mv[off: off + plen])
                put(bytes([INFO_TAG]))
            elif ptype == 11:
                put(struct.pack("<QQ", 11, len(tags_payload)))
                put(tags_payload)
            else:
                put(mv[off - 16: off + plen])
    got = h.hexdigest()
    print(label, got, "MATCH" if got == want else "MISMATCH")
    sys.exit(0 if got == want else 1)


if __name__ == "__main__":
    main()
