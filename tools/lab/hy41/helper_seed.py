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


def warm_fourth(priority):
    """Trade eight local experts for eight from each XTX's 39-slot cold bank."""
    shape = struct.Struct("<65536I")
    result = list(shape.unpack(priority))
    for layer in range(1, 42):
        for base in (168, 340):
            start = layer * 512 + base
            ids = sorted(range(start, start + 172), key=result.__getitem__)
            if len({result[i] for i in ids}) != 172:
                raise ValueError("expected distinct hot-first priorities per XTX")
            # Take every eighth of the hottest 64, replacing the warmest
            # eight in the 39-slot bank. Leave rank zero and padding intact.
            for hot, cold in zip(ids[7:64:8], ids[133:141], strict=True):
                result[hot], result[cold] = result[cold], result[hot]
    return shape.pack(*result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--histogram", type=Path)
    source.add_argument("--warm-fourth", type=Path, metavar="PRIORITIES",
                        help="rebalance the 39-slot bank using an existing hot-first seed")
    args = parser.parse_args()
    data = (warm_fourth(args.warm_fourth.read_bytes()) if args.warm_fourth
            else seed(args.histogram.read_bytes() if args.histogram else None))
    with args.output.open("xb") as out:
        out.write(data)
