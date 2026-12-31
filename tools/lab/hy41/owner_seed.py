"""Give the 6900 XT cold whole experts evenly from three GPU ownership ranges."""
import argparse
import struct
from pathlib import Path

SHAPE = struct.Struct("<65536I")


def cold(histogram, xtx=172):
    if xtx not in (172, 192, 204):
        raise ValueError("unknown owner map")
    counts = SHAPE.unpack(histogram)
    ranks = [0] * len(counts)
    spans = (0, 512 - 2*xtx, 512 - xtx, 512)
    # Layer first within each priority. A partial round can differ by one
    # expert per layer and device. The only helper fills from priority zero.
    for layer in range(1, 42):
        base = layer * 512
        for r in range(3):
            ids = range(base + spans[r], base + spans[r+1])
            for i, idx in enumerate(sorted(ids, key=lambda x: counts[x])):
                ranks[idx] = (3*i + r)*41 + layer - 1
    return SHAPE.pack(*ranks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("histogram", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--owner", type=int, choices=(172, 192, 204), default=172)
    args = cli.parse_args()
    with args.output.open("xb") as out:
        out.write(cold(args.histogram.read_bytes(), args.owner))
