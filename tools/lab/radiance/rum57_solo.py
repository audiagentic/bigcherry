"""Score the RUM57 fixed prompt pairs. Supply A3 N3, then optionally A4 N4."""

import argparse
import json
from pathlib import Path

import numpy as np


def paired(shipped, mixed):
    """Return percentage gain, interval and half-width in percentage points."""
    diffs = (mixed - shipped) * 100 / shipped.mean()
    rng = np.random.default_rng(57)
    means = np.concatenate([rng.choice(diffs, (1000, len(diffs))).mean(axis=1) for _ in range(100)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return diffs.mean(), lo, hi, (hi - lo) / 2


def verdict(step_pct, hi, half_width, n):
    if half_width > 1.5:
        return "add 64" if n == 64 else "not decided"
    return "pass" if step_pct <= 0.5 and hi >= 0 else "fail"


def read(dirs):
    rows = []
    for root in dirs:
        batch = list(map(json.loads, (root / "rounds.jsonl").read_text().splitlines()))
        if len(batch) != 64:
            raise ValueError(f"incomplete run in {root}")
        for r in batch:
            u = r["usage"]
            if u["completion_tokens"] != 256 or u["prompt_tokens_details"]["cached_tokens"]:
                raise ValueError("wrong length or cached prefix")
        rows.extend(batch)
    return rows


def report(a, b):
    if [r["sha"] for r in a] != [r["sha"] for r in b] or len({r["sha"] for r in a}) != len(a):
        raise ValueError("need distinct prompts paired in order")
    print("family n equal steps_A accepted_A steps_N accepted_N ms_A ms_N step_pct tps_A tps_N gain lo hi half")
    for name in ["all", "agent", "code", "prose", "chat"]:
        x, y = ([r for r in rows if name == "all" or r["kind"] == name] for rows in (a, b))
        if len(x) != len(y) or (name != "all" and len(x) != len(a) // 4):
            raise ValueError("unbalanced families")
        u, v = (np.array([r["tps"] for r in rows]) for rows in (x, y))
        c, d = (np.median([r["stats"]["decode_ms_per_step"] for r in rows]) for rows in (x, y))
        totals = []
        for rows in (x, y):
            totals.append(sum(r["stats"]["steps_decode"] for r in rows))
            totals.append(sum(p["accepted"] for r in rows for p in r["stats"]["positions"]))
        same = sum(r["output"] == s["output"] for r, s in zip(x, y, strict=True))
        gain, lo, hi, half = paired(u, v)
        step = 100 * (d / c - 1)
        numbers = (c, d, step, u.mean(), v.mean(), gain, lo, hi, half)
        print(name, len(x), same, *totals, *(f"{z:.5f}" for z in numbers))
        if name == "all":
            print(verdict(step, hi, half, len(a)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dirs", type=Path, nargs="+")
    args = parser.parse_args()
    if len(args.dirs) not in (2, 4):
        parser.error("supply one or two pairs of start directories")
    report(read(args.dirs[::2]), read(args.dirs[1::2]))
