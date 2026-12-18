#!/usr/bin/env python3
"""One layout on two builds, alternating A B A B: greedy token IDs, decode step time, first-token time.

    two_build_check.py BUILD_A BUILD_B LAYOUT.yaml OUT [--set PATH=VALUE ...] [--set-b PATH=VALUE ...] [--rounds N] [--expect TEXT]

Each BUILD is a complete build or installed release prefix; OUT must not exist; BC_MODEL_ROOT names the model store.
Needs the layout's cards to itself (call it under the host's lease). Each start is managed, at stock power; a build keeps
its own work root, so its second start reuses its stored plan. Passes (exit 0) when every start returns the same token IDs.
--set-b edits only side B's copy of the layout: pass one build twice to compare two settings of one layout.
--expect TEXT reports, per start, which helper logs hold TEXT.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import arm_yaml  # noqa: E402
from bigcherry.bench import served_run  # noqa: E402
from bigcherry.bench.reuse import completion, corpus_ids, get_text  # noqa: E402

PROMPTS = ("Explain in detail how a suspension bridge carries its load.",
           "Write a Python function that merges two sorted lists, then explain it.",
           "List the planets in order and say one thing about each.")
LONG = " ".join(f"Record {i}: the depot received {i * 7 % 91} crates and shipped {i * 5 % 83}." for i in range(1500))
TOKENS = 256


def counter(text: str, name: str) -> float:
    return sum(float(v) for v in re.findall(rf"^{re.escape(name)}(?:\{{[^}}]*\}})? (\S+)$", text, re.M))


def run_start(args, build: Path, side: str, folder: Path) -> dict:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    folder.mkdir()
    native = folder / f"{args.layout.stem}.yaml"
    arm_yaml.write_arm(args.layout, native, [*args.set, *(args.set_b if side == "b" else []), "x-bigcherry.power.profile=stock", f"server.port={port}"])
    arm = served_run.Arm(build=build, config=native.stem, native_config=native, configs=folder,
                         model_root=Path(os.environ["BC_MODEL_ROOT"]), work_root=args.out / f"work-{side}")
    with served_run.served(arm, folder, start_timeout_s=args.start_timeout) as (url, _manifest):
        model = json.loads(get_text(url, "/v1/models"))["data"][0]["id"]
        ids = [corpus_ids(url, model, prompt, 1) for prompt in PROMPTS]
        long_ids = corpus_ids(url, model, LONG, 1)
        start = time.monotonic()
        completion(url, model, long_ids, 1, 900)
        first = time.monotonic() - start
        before = get_text(url, "/metrics")
        replies = [completion(url, model, prompt, TOKENS, 900)["reply"] for prompt in ids]
        after = get_text(url, "/metrics")
        steps, seconds = (counter(after, n) - counter(before, n) for n in
                          ("radiance:engine_steps_decode_total", "radiance:engine_step_seconds_decode_total"))
        session = json.loads((folder / served_run.RUN_SUBDIR / "session.json").read_text(encoding="utf-8"))
        logs = [p["log"] for p in session["processes"] if re.fullmatch(r"helper\d+", p["role"])]
        seen = [bool(args.expect) and args.expect in Path(log).read_text(errors="replace") for log in logs]
    (folder / "tokens.json").write_text(json.dumps(replies) + "\n")
    return {"replies": replies, "ms_step": 1000 * seconds / steps, "steps": int(steps), "first_s": first,
            "long_tokens": len(long_ids), "expect": seen}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("build_a", type=Path)
    ap.add_argument("build_b", type=Path)
    ap.add_argument("layout", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--set", action="append", default=[], help="an arm_yaml.py edit applied to both builds")
    ap.add_argument("--set-b", action="append", default=[], help="an arm_yaml.py edit applied to side B only")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--expect", default="")
    ap.add_argument("--start-timeout", type=float, default=900.0)
    args = ap.parse_args()
    args.build_a, args.build_b, args.layout, args.out = (p.resolve() for p in
                                                         (args.build_a, args.build_b, args.layout, args.out))
    args.out.mkdir()
    reference, differ = None, 0
    for round_ in range(args.rounds):
        for side, build in (("a", args.build_a), ("b", args.build_b)):
            got = run_start(args, build, side, args.out / f"{side}{round_}")
            reference = reference or got["replies"]
            bad = [i for i, (x, y) in enumerate(zip(reference, got["replies"])) if x != y]
            differ += len(bad)
            print(f"{side}{round_}: {got['ms_step']:.2f} ms/step over {got['steps']}, first token "
                  f"{got['first_s']:.3f} s ({got['long_tokens']} tokens), replies differing from a0: {bad}, "
                  f"helpers with the expected line: {got['expect']}", flush=True)
    print("PASS" if not differ else "FAIL")
    return 0 if not differ else 1


if __name__ == "__main__":
    raise SystemExit(main())
