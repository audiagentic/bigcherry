#!/usr/bin/env python3
"""Measure an expert heat for a whole-helper arm and keep it in the work root, so no baseline depends on a lost file.

A whole-helper arm plans its owner map from a heat histogram (`x-bigcherry.handoff.heat`). The seed decides the draft
acceptance and the step count (the 2026-12-11 seed-gap evidence: 209 steps from a hot-first file, 194 from a measured
one), so the seed must be reproducible. This tool serves the arm once from an empty seed, drives a fixed prompt family,
and keeps the engine's own raw routed-expert counts (rank 0 of `handoff.histogram`) as the heat.

    measure_heat.py --arm ARM.yaml --build BUILD --work-root ROOT [--force]

The result is `<work-root>/heat/<key>.heat` with a `<key>.json` receipt. The key names what decides the counts and
nothing about the engine build or release (a heat is reused across rebuilds): the model container's identity, the expert
split and the calibration-set id. A second call with the same key reuses the file; `--force` measures again. Needs the
card lease (it starts the arm); `--print-path` and the key functions are card-free.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import tempfile
import time
from pathlib import Path

# The calibration set: stream_bench's word-list prompt family, fixed here (not tuned, not hand-picked text). Decode-weighted:
# short prompts, long generations. A changed set is a changed id, so an old heat is never reused for it.
CALIBRATION_SET = {"id": "streambench-w256-s1-8-t256", "prompt_words": 256, "seeds": list(range(1, 9)), "max_tokens": 256}
EDGE = 1 << 20


def model_identity(path: Path) -> str:
    """Container identity without reading it whole: size plus the hashes of its first and last MiB."""
    size = path.stat().st_size
    digest = hashlib.sha256(str(size).encode())
    with path.open("rb") as handle:
        digest.update(handle.read(EDGE))
        handle.seek(max(0, size - EDGE))
        digest.update(handle.read(EDGE))
    return digest.hexdigest()[:16]


def read_arm(arm: Path) -> tuple[str, str]:
    """(model path relative to the model root, expert split) from a native arm YAML ('' split: none authored)."""
    text = arm.read_text(encoding="utf-8")
    model = re.search(r"^\s+model:\s*\"?([^\"\n]+?)\"?\s*$", text, re.M)
    if not model:
        raise SystemExit(f"{arm}: no model: key")
    split = re.search(r"^\s+expert-split:\s*\"?([0-9, ]+?)\"?\s*$", text, re.M)
    return model.group(1), (split.group(1).replace(" ", "") if split else "")


def store_key(model_file: Path, split: str, calibration: dict = CALIBRATION_SET) -> str:
    return f"{model_identity(model_file)}-split{split.replace(',', '_') or 'none'}-{calibration['id']}"


def heat_path(work_root: Path, key: str) -> Path:
    return work_root / "heat" / f"{key}.heat"


def validate_histogram(data: bytes) -> None:
    if not data or len(data) % 4:
        raise ValueError("a heat histogram is a whole number of u32 counts")
    counts = struct.unpack(f"<{len(data) // 4}I", data)
    if not sum(counts):
        raise ValueError("the histogram is empty: no routed expert was counted")


def write_store(work_root: Path, key: str, data: bytes, receipt: dict) -> Path:
    """Atomic: a reader never sees a partial heat. The receipt lands first, so a heat file is never without one."""
    validate_histogram(data)
    final = heat_path(work_root, key)
    final.parent.mkdir(parents=True, exist_ok=True)
    receipt = receipt | {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "key": key}
    for target, payload in ((final.with_suffix(".json"), (json.dumps(receipt, indent=1) + "\n").encode()), (final, data)):
        with tempfile.NamedTemporaryFile(dir=final.parent, delete=False) as tmp:
            tmp.write(payload)
        os.replace(tmp.name, target)
    return final


def rewrite_arm(arm: Path, out: Path, seed: Path, histogram: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import arm_yaml
    arm_yaml.write_arm(arm, out, [f"x-bigcherry.handoff.heat={seed}", "x-bigcherry.handoff.heat-form=counts",   # the engine's raw counts
                                  f"x-bigcherry.handoff.histogram={histogram}",
                                  "x-bigcherry.handoff.histogram-period-s=1"])


def measure(args, key: str, model: str, split: str) -> Path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from bigcherry.bench import served_run, stream_bench
    work = Path(tempfile.mkdtemp(prefix="measure-heat-", dir=args.scratch))
    seed = work / "empty.heat"
    seed.write_bytes(bytes(4 * 128 * 256))   # the engine's padded layer domain, all counts zero
    histogram = work / "live.hist"
    arm_file = work / "arm.yaml"
    rewrite_arm(args.arm, arm_file, seed, histogram)
    arm = served_run.Arm(build=args.build, config="measure-heat", native_config=arm_file, configs=args.configs,
                         model_root=args.model_root, work_root=args.work_root)
    with served_run.served(arm, work / "run", start_timeout_s=args.start_timeout) as (url, _manifest):
        for seed_n in CALIBRATION_SET["seeds"]:
            stream_bench.main(["--url", url, "--streams", "1", "--no-calibrate", "--prompt-tokens",
                               str(CALIBRATION_SET["prompt_words"]), "--max-tokens", str(CALIBRATION_SET["max_tokens"]),
                               "--reps", "1", "--seed", str(seed_n), "--output", str(work / f"bench-{seed_n}.json")])
        time.sleep(3)   # one more publication period after the last token
    data = Path(str(histogram) + ".rank0").read_bytes()
    return write_store(args.work_root, key, data, {"arm": str(args.arm), "model": model, "expert_split": split,
                                                   "calibration": CALIBRATION_SET, "measured_at": time.time()})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", type=Path, required=True, help="native arm YAML (a whole-helper arm)")
    ap.add_argument("--work-root", type=Path, required=True)
    ap.add_argument("--model-root", type=Path, default=Path("/work/models"))
    ap.add_argument("--build", type=Path, help="installed build to serve with (not needed for --print-path)")
    ap.add_argument("--configs", type=Path, help="named-config directory of the build's repository")
    ap.add_argument("--scratch", type=Path, default=Path(tempfile.gettempdir()))
    ap.add_argument("--start-timeout", type=float, default=1800.0)
    ap.add_argument("--force", action="store_true", help="measure again even when the key is stored")
    ap.add_argument("--print-path", action="store_true", help="print the stored heat's path (or the one it would have) and exit")
    args = ap.parse_args(argv)
    model, split = read_arm(args.arm)
    key = store_key(args.model_root / model, split)
    path = heat_path(args.work_root, key)
    if args.print_path or (path.is_file() and not args.force):
        print(path)
        return 0 if path.is_file() else 1
    if not args.build or not args.configs:
        ap.error("--build and --configs are needed to measure")
    print(measure(args, key, model, split))
    return 0


if __name__ == "__main__":
    sys.exit(main())
