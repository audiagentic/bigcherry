#!/usr/bin/env python3
"""RAD06: derive small-lane (decode-sized) helper captures from real large-lane captures, for `r3_moe_worker --replay[-sweep]`.

A capture (format 5, moe-remote/worker_harness.h CaptureHeader) is: nine uint32 {magic, version, layer, rows, route_count,
hidden, experts, top_k, act_group}, the layer's slot map (experts int32), route_count 8-byte routes (the first uint16 holds
the token row in its low 12 bits), then rows x hidden E4M3 activation codes and rows x (hidden / act_group) float scales.
This keeps the first N tokens: their routes and their activation rows, with the header rewritten. N <= 8 takes the helper's
small (decode) lane, so the replay exercises the pre-queued GEMV path a decode step uses.

  python3 small_capture.py OUT_DIR [--rows 8] CAPTURE.bin...
"""
import argparse
import os
import struct

HEADER = struct.Struct('<9I')
VERSION = 5
ROUTE_BYTES = 8
TOKEN_MASK = 0xFFF


def shrink(data, rows_kept):
    """The capture `data` cut to its first `rows_kept` tokens."""
    magic, version, layer, rows, count, hidden, experts, top_k, group = HEADER.unpack_from(data)
    if version != VERSION:
        raise ValueError('capture format %d, not %d' % (version, VERSION))
    scales = hidden // group * 4
    slots_end = HEADER.size + experts * 4
    q = slots_end + count * ROUTE_BYTES
    s = q + rows * hidden
    if len(data) != s + rows * scales:
        raise ValueError('capture is %d bytes, its header says %d' % (len(data), s + rows * scales))
    n = min(rows_kept, rows)
    routes = [data[i:i + ROUTE_BYTES] for i in range(slots_end, q, ROUTE_BYTES)]
    keep = [r for r in routes if struct.unpack_from('<H', r)[0] & TOKEN_MASK < n]
    return b''.join([HEADER.pack(magic, version, layer, n, len(keep), hidden, experts, top_k, group),
                     data[HEADER.size:slots_end], *keep, data[q:q + n * hidden], data[s:s + n * scales]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--rows', type=int, default=8)
    ap.add_argument('files', nargs='+')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for path in a.files:
        with open(path, 'rb') as f:
            out = shrink(f.read(), a.rows)
        dst = os.path.join(a.out, 'small-' + os.path.basename(path))
        with open(dst, 'wb') as f:
            f.write(out)
        layer, rows, count = HEADER.unpack_from(out)[2:5]
        print('%s: layer %d, %d rows, %d routes' % (dst, layer, rows, count))


if __name__ == '__main__':
    main()
