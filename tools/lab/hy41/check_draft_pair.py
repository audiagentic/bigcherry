"""Check the engine receipts for the isolated 1M Hy4.1 XTX pair trial."""

import argparse
import re
from pathlib import Path


def verify(launch, engine, *, local=False, depth=2):
    if not re.search(r"(?m)^\s*kv-cache-tokens\s+1048576\s", launch):
        raise ValueError("expected one 1M KV pool")
    for pattern in (r"--kv-cache-dtype\s+i8\s", r"--ngram-placement\s+ram\s",
                    rf"speculation: 'dfly2\.1' proposes {depth} token"):
        if not re.search(pattern, engine):
            raise ValueError(f"missing setting or disabled drafting: {pattern}")
    lanes = {
        tuple(map(int, x))
        for x in re.findall(
            r"HY01 draft rank=(\d+) attention=(\d+) ffn=(\d+) vocab=\[(\d+),(\d+)\) local_correction=1",
            engine,
        )
    }
    expected = {
        (0, 1, 9216, 0, 120832),
        (1, 0, 0, 0, 0),
        (2, 0, 0, 0, 0),
    } if local else {
        (0, 1, 0, 0, 0),
        (1, 0, 4608, 0, 60416),
        (2, 0, 4608, 60416, 120832),
    }
    if lanes != expected:
        raise ValueError(f"wrong draft partitions: {sorted(lanes)}")
    sizes = [int(x) for x in re.findall(r"weights in RAM \d+ bytes +host pool \d+ bytes +KV (\d+) bytes", launch)]
    if len(sizes) != 3 or not (8 * 2**30 < sizes[0] < 9 * 2**30 and max(sizes[1:]) <= 2**20):
        raise ValueError(f"KV ownership or size changed: {sizes}")
    return sizes


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("launch", type=Path)
    cli.add_argument("engine", type=Path)
    cli.add_argument("--local", action="store_true")
    cli.add_argument("--depth", type=int, default=2)
    args = cli.parse_args()
    print("KV bytes by rank", verify(args.launch.read_text(), args.engine.read_text(), local=args.local, depth=args.depth))
