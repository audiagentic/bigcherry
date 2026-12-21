"""Compare the first 32 captured rows of a TP1 reference and a TP3 run."""

import argparse
import json
from pathlib import Path

import numpy as np


def read(root, rank, block, name, width=3072):
    path = root / f"r{rank}-{block:02d}-{name}.raw"
    dtype = {
        "input": "i1",
        "codes": "i1",
        "ids": "<i4",
        "weights": "<f4",
        "logits": "<f4",
        "bias": "<f4",
        "scales": "<f4",
    }.get(name, "<u2")
    rows = 1 if name == "bias" else 32
    if path.stat().st_size != rows * width * np.dtype(dtype).itemsize:
        raise ValueError(f"invalid shape in {path}")
    a = np.fromfile(path, dtype).reshape(rows, width)
    if dtype == "<u2":
        a = (a.astype("<u4") << 16).view("<f4")
    if not np.isfinite(a).all():
        raise ValueError(f"nonfinite values in {path}")
    return a


def diff(a, b):
    if a.shape != b.shape:
        raise ValueError("incompatible tensor shapes")
    mask = a != b
    first = np.flatnonzero(mask.any(axis=1))
    x = a.astype(np.float64)
    return {
        "count": int(mask.sum()),
        "first_row": int(first[0]) if first.size else None,
        "relative_l2": float(
            np.sqrt(np.square(x - b).sum() / max(1e-30, np.square(x).sum()))
        ),
    }


def round_bf16(a):
    bits = a.astype("<f4").view("<u4")
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).view("<f4")


def margins(logits, bias, ids):
    if (
        np.any(ids < 0)
        or np.any(ids >= logits.shape[1])
        or np.any(np.diff(np.sort(ids)) == 0)
    ):
        raise ValueError("invalid top-k membership")
    scores = 1 / (1 + np.exp(-np.clip(logits, -80, 80))) + bias
    selected = np.take_along_axis(scores, ids, axis=1)
    np.put_along_axis(scores, ids, -np.inf, axis=1)
    gap = selected.min(axis=1) - scores.max(axis=1)
    # A negative gap means the observed selection cannot be explained by
    # this CPU reconstruction. Do not report it as a top-k boundary.
    return [float(v) if v >= 0 else None for v in gap]


def compare(ref, run):
    def base(name, width=3072):
        return read(ref, 0, block, name, width)

    def shards(name, widths):
        return [read(run, r, block, name, w) for r, w in enumerate(widths)]

    def replicated(name, width=3072):
        a = base(name, width)
        b = shards(name, [width] * 3)
        result[name] = {
            "reference": [diff(a, x) for x in b],
            "rank_zero": [diff(b[0], x) for x in b[1:]],
        }
        return [a, *b]

    layers = []
    first = [None] * 32
    ffn = {int(p.name.split("-")[1]) for p in ref.glob("r0-*-ffn.raw")}
    routes = {int(p.name.split("-")[1]) for p in ref.glob("r0-*-ids.raw")}
    if len(ffn) != 32 or not routes or not routes <= ffn:
        raise ValueError("incomplete reference trace")
    for block in range(40):
        result = {"block": block}
        layers.append(result)
        replicated("mix", 9216)
        replicated("input")
        if block == 0:
            for name, div in (("codes", 1), ("scales", 128)):
                parts = shards(name, [w // div for w in (640, 640, 256)])
                result[name] = diff(
                    base(name, 1536 // div), np.concatenate(parts, axis=1)
                )
            partial = shards("partial", [3072] * 3)
            replay = [read(ref, r, 0, "replay") for r in range(3)]
            result["replay_partials"] = [
                diff(a, b) for a, b in zip(replay, partial, strict=True)
            ]
            replay_sum = round_bf16((replay[0] + replay[1]) + replay[2])
            device = replicated("reduced")
            result["replay_sum"] = [diff(a, replay_sum) for a in device]
            simulated = round_bf16((partial[0] + partial[1]) + partial[2])
            result["rounded_sum"] = [diff(x, simulated) for x in device]
            result["tp1_local"] = diff(device[0], base("partial"))
        if block in ffn:
            replicated("ffn", 9216)
        if block in routes:
            ids = replicated("ids", 10)
            replicated("weights", 10)
            logits = replicated("logits", 512)
            bias = replicated("bias", 512)
            gaps = [margins(*args) for args in zip(logits, bias, ids, strict=True)]
            changed = [
                np.flatnonzero(np.any(np.sort(x) != np.sort(ids[0]), axis=1)).tolist()
                for x in ids[1:]
            ]
            result.update(changed=changed, margins=gaps)
            for row in changed[0]:
                if first[row] is None:
                    first[row] = block
    return {"first_membership_change_rank0": first, "layers": layers}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.run), allow_nan=False))
