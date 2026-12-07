"""tickets.py: build DQI tickets = file A' + INFO_TAG 'e1:<n>' + INFO_TAG 'reroll:r46zd20Aa' (last op kept).
  sha  <ticket_with_one_trailing_reroll_tag.kmb> n1 n2 ...   -> prints sha256 per n (in memory)
  make <ticket.kmb> n out.kmb
Built on midprize_nb_reroll.py (ThemBones, Apache-2.0)."""
import hashlib, struct, sys
import midprize_nb_reroll as R

def file_a(buf):
    chunks = []
    R.file_a_from_reroll(buf, None, chunks)
    return b''.join(chunks)

def with_tags(buf_a, tags, out_path=None):
    mv = memoryview(buf_a)
    head, counts, packets = R.kmb_layout(buf_a)
    _, toff, tlen = [p for p in packets if p[0] == 11][0]
    ends, data = R._tags_packet(mv, toff, tlen)
    data = bytes(data)
    for t in tags:
        tb = t.encode('utf-8'); ends.append((ends[-1] if ends else 0) + len(tb)); data += tb
    tags_payload = struct.pack('<Q', len(ends)) + struct.pack(f'<{len(ends)}Q', *ends) + data
    counts = list(counts); counts[0] += len(tags); counts[7] += len(tags); counts[8] += sum(len(t.encode()) for t in tags)
    h = hashlib.sha256(); fh = open(out_path, 'wb') if out_path else None
    def sink(b):
        h.update(b)
        if fh: fh.write(b)
    R._emit(head, counts, packets, mv, bytes([R.INFO_TAG_OP] * len(tags)), tags_payload, sink)
    if fh: fh.close()
    return h.hexdigest()

if __name__ == '__main__':
    buf = open(sys.argv[2], 'rb').read()
    a = file_a(buf)
    if sys.argv[1] == 'sha':
        for n in sys.argv[3:]:
            print(n, with_tags(a, [f'e1:{n}', 'reroll:r46zd20Aa']), flush=True)
    else:
        print(with_tags(a, [f'e1:{sys.argv[3]}', 'reroll:r46zd20Aa'], sys.argv[4]))
