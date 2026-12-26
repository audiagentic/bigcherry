"""Check the ABBA timing grid, then report the two junctions separately."""

import sys
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median


def read(log, shapes):
    cells = {}
    key = None
    checks = set()
    for line in log.splitlines():
        if line.startswith("m="):
            fields = dict(pair.split("=") for pair in line.split())
            m, n, pad, fp32, output, chain, k, after = (
                int(fields[field])
                for field in ["m", "n", "pad", "fp32", "output", "chain", "k", "next"]
            )
            if not k:
                checks.add((m, n, pad, fp32, output, chain))
                key = None
                continue
            key = (chain, m, shapes.index((k, after)))
            if key in cells or (n, pad, fp32, output) != (6656, 0, 1, 1):
                raise ValueError(line)
            cells[key] = []
        elif line.startswith("pass="):
            fields = dict(pair.split("=") for pair in line.split())
            t = float(fields["us"])
            i = len(cells[key])
            if (
                int(fields["pass"]) != i
                or fields["arm"] != "ABBA"[i % 4]
                or not isfinite(t)
                or t <= 0
            ):
                raise ValueError(line)
            cells[key].append(t)
    expected = {
        (m, n, 8 * f, f, y, int(m <= 64))
        for m, n, f, y in product(
            [*range(1, 65), 2048], (256, 6656), range(2), range(2)
        )
    }
    if checks != expected or set(cells) != set(
        product(range(2), (1, 8, 32, 64), range(2))
    ):
        raise ValueError("wrong case grid")
    if any(len(samples) != 12 for samples in cells.values()):
        raise ValueError("incomplete ABBA run")
    return cells


def savings(values):
    return median(
        (a - b + d - c) / 2
        for a, b, c, d in (values[i : i + 4] for i in range(0, 12, 4))
    )


def main(xtx, r9700):
    cards = [
        read(Path(path).read_text(), shapes)
        for path, shapes in (
            (xtx, [(1024, 14848), (7424, 1024)]),
            (r9700, [(2048, 10240), (5120, 2048)]),
        )
    ]
    for chain, m in product([1, 0], (1, 8, 32, 64)):
        pairs = [[savings(card[chain, m, j]) for j in range(2)] for card in cards]
        # Use the smaller saving at each site. Exclude the final FFN in the estimate.
        attn, ffn = map(min, zip(*pairs))
        screen = 52 * (attn + ffn)
        threshold = {8: 240, 32: 420, 64: 630}.get(m)
        decision = "info"
        if chain and threshold:
            decision = "review" if screen >= threshold else "stop"
        print(
            f"chain={chain} rows={m} us_saved_xtx_r9700={pairs} "
            f"screen104_us={screen:.3f} estimate103_us={screen - ffn:.3f} {decision}"
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
