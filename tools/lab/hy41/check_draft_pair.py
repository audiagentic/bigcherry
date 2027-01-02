"""Check the engine receipts for the isolated 1M Hy4.1 XTX pair trial."""

import argparse
import json
import re
from pathlib import Path


def verify_pools(launch, attention):
    if not re.search(r"(?m)^\s*kv-cache-tokens\s+1048576\s", launch):
        raise ValueError("expected one 1M KV pool")
    sizes = [int(x) for x in re.findall(r"weights in RAM \d+ bytes +host pool \d+ bytes +KV (\d+) bytes", launch)]
    # At 1M, 656 latent and 64 index bytes per position cost 720 MiB
    # per long layer. A local 512-token window set for eight slots costs
    # 135 MiB plus block rounding, step buffers and checkpoint state.
    pairs = attention.get("layer_pairs", 0)
    share = attention.get("window_heads", 0)
    if pairs not in range(4) or share not in (0, 8, 16) or len(sizes) != 3:
        raise ValueError("invalid split or missing rank")
    for i, count in enumerate((12 - 2 * pairs, pairs, pairs)):
        extra = sizes[i] / 2**20 - count * 720
        lo, hi = (135, 192) if i == 0 or share else (0, 1)
        if not lo <= extra <= hi:
            raise ValueError(f"KV ownership or size changed on rank {i}: {sizes}")
    return sizes


def verify(launch, engine, *, depth=2, attention=None, solo=False):
    sizes = verify_pools(launch, attention or {})
    threshold = (attention or {}).get("gate_rows", 0)
    if threshold:
        receipts = {tuple(map(int, x)) for x in re.findall(
            r"HY01 split gate rank=(\d+) max_rows=(\d+)", engine
        )}
        if (type(threshold) is not int or not 1 <= threshold <= 16
                or attention.get("window_heads") or attention.get("projection_heads")
                or receipts != {(r, threshold) for r in range(3)}):
            raise ValueError("wrong gate partition or row limit")
    proposal = (rf"speculation: 'dfly2\.1' proposes {depth} token" if depth
                else r"--num-speculative-tokens\s+0\s")
    for pattern in (r"--kv-cache-dtype\s+i8\s", r"--ngram-placement\s+ram\s",
                    proposal):
        if not re.search(pattern, engine):
            raise ValueError(f"setting or draft mode does not match: {pattern}")
    if solo and (depth not in (2, 3, 4) or (attention or {}).get("layer_pairs")):
        raise ValueError("solo draft needs two to four proposals and one KV owner")
    if not depth:
        return sizes
    lanes = {
        tuple(map(int, x))
        for x in re.findall(
            r"HY01 draft rank=(\d+) attention=(\d+) ffn=(\d+) vocab=\[(\d+),(\d+)\) local_correction=1",
            engine,
        )
    }
    expected = {
        (0, 1, 0, 0, 0),
        (1, 0, 4608, 0, 60416),
        (2, 0, 4608, 60416, 120832),
    }
    if solo:
        expected = {
            (0, 1, 9216, 0, 120832),
            (1, 0, 0, 0, 0),
            (2, 0, 0, 0, 0),
        }
    if lanes != expected:
        raise ValueError(f"wrong draft partitions: {sorted(lanes)}")
    return sizes


def verify_spare(engine, limit):
    # The cap is per rank and does not include required expert spill.
    # Zero keeps the engine's default spare sizing.
    if limit == 0:
        return
    totals = re.findall(r"[+](\d+) MiB donor headroom", engine)
    if not totals or any(int(n) > 3 * limit for n in totals):
        raise ValueError(f"unverified or excessive donor headroom for {limit} MiB per rank")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("launch", type=Path)
    cli.add_argument("engine", type=Path)
    cli.add_argument("--depth", type=int, default=2)
    cli.add_argument("--solo", action="store_true", help="require a rank-zero drafter and a single KV owner")
    cli.add_argument("--placement", type=Path, help="runtime experts.json for a split trial")
    args = cli.parse_args()
    engine = args.engine.read_text()
    plan = None
    if args.placement:
        placement = json.loads(args.placement.read_bytes())
        verify_spare(engine, placement["donor_mib"])
        plan = placement.get("attention")
    print("KV bytes by rank", verify(args.launch.read_text(), engine, depth=args.depth, attention=plan, solo=args.solo))
