"""Produce a layer-balanced cold seed or learn expert order from a HY01 histogram."""

import argparse
import struct
from pathlib import Path


def seed(histogram=None):
    shape = struct.Struct("<65536I")  # 128 mailbox layers, 512 experts
    counts = shape.unpack(histogram) if histogram is not None else [0] * 65536
    result = [0] * len(counts)
    for layer in range(1, 42):
        start = layer * 512
        order = sorted(range(start, start + 512), key=lambda i: -counts[i])
        for priority, index in enumerate(order):
            # Spread the first and last slices over all routed layers.
            result[index] = priority * 41 + layer - 1
    return shape.pack(*result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--histogram", type=Path)
    args = parser.parse_args()
    data = seed(args.histogram.read_bytes() if args.histogram else None)
    with args.output.open("xb") as out:
        out.write(data)
