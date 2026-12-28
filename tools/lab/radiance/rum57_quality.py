"""Compare the two RUM57 static rankings on aligned corpus-4 KL rows."""

import argparse
from pathlib import Path

import numpy as np


def interval(delta):
    """Bootstrap contiguous blocks. Keep the partial final block at its actual weight."""
    starts = np.arange(0, len(delta), 256)
    lengths = np.diff(np.append(starts, len(delta)))
    sums = np.add.reduceat(delta, starts)
    ids = np.random.default_rng(57).integers(len(starts), size=(100_000, len(starts)))
    samples = sums[ids].sum(axis=1) / lengths[ids].sum(axis=1)
    return np.percentile(samples, [2.5, 97.5])


def read(path):
    rows = np.fromfile(path, "<f4").reshape(8240, 4).astype(float)
    if not np.isfinite(rows).all() or not np.isin(rows[:, 3], [0, 1]).all():
        raise ValueError("invalid KL rows")
    return rows


def report(a, n, b):
    for name, rows in [("shipped1", a), ("mixed", n), ("shipped2", b)]:
        print(name, "KL", rows[:, 0].mean(), "top1", rows[:, 3].mean())
    if not np.array_equal(a, b):
        diff = b[:, 0] - a[:, 0]
        print("shipped2 minus shipped1", diff.mean(), *interval(diff))
    shipped = (a[:, 0] + b[:, 0]) / 2
    delta = n[:, 0] - shipped
    lo, hi = interval(delta)
    half = (hi - lo) / 2
    print("mixed minus shipped", delta.mean(), lo, hi, "half-width", half, "limit", 0.2 * shipped.mean())
    print("not decided" if half > 0.2 * shipped.mean() else "fail" if lo > 0 else "pass")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path, nargs=3, help="shipped, mixed, shipped .rows files")
    report(*(read(file) for file in parser.parse_args().rows))
