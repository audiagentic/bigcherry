#!/usr/bin/env python3
"""Greedy token IDs of one layout with the native pre-queue off and auto (RUM26 N3).

    prequeue_token_check.py BUILD LAYOUT.yaml OUT [--set PATH=VALUE ...]

BUILD is a complete build or installed release prefix; LAYOUT.yaml a serving config or a variant of one; OUT must not exist;
BC_MODEL_ROOT names the model store. Needs the layout's cards to itself (call it under the host's lease). Each arm is one
managed start; three prompts run one after another at temperature 0, twice over. Passes (exit 0) when the auto arm's IDs
equal the off arm's and every helper of the auto arm, and none of the off arm, logged that the pre-queue is on.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import arm_yaml  # noqa: E402
from bigcherry.bench import served_run  # noqa: E402
from bigcherry.bench.reuse import completion, corpus_ids, get_text  # noqa: E402

ON = "native IQ8R prequeue on"
PROMPTS = ("Explain in detail how a suspension bridge carries its load.",
           "Write a Python function that merges two sorted lists, then explain it.",
           "List the planets in order and say one thing about each.")
TOKENS = 192


def run_arm(args, mode: str) -> tuple[list[list[int]], list[bool]]:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    folder = args.out / mode
    folder.mkdir()
    native = folder / f"{args.layout.stem}.yaml"
    arm_yaml.write_arm(args.layout, native, [*args.set, f"x-bigcherry.handoff.prequeue={mode}",
                                             "x-bigcherry.power.profile=stock", f"server.port={port}"])
    arm = served_run.Arm(build=args.build, config=native.stem, native_config=native, configs=folder,
                         model_root=Path(os.environ["BC_MODEL_ROOT"]), work_root=args.out / "work")
    with served_run.served(arm, folder, start_timeout_s=args.start_timeout) as (url, _manifest):
        model = json.loads(get_text(url, "/v1/models"))["data"][0]["id"]
        ids = [corpus_ids(url, model, prompt, 1) for prompt in PROMPTS]
        replies = [completion(url, model, prompt, TOKENS, 900)["reply"] for _ in range(2) for prompt in ids]
        session = json.loads((folder / served_run.RUN_SUBDIR / "session.json").read_text(encoding="utf-8"))
        logs = [p["log"] for p in session["processes"] if re.fullmatch(r"helper\d+", p["role"])]
        on = [ON in Path(log).read_text(errors="replace") for log in logs]
    (folder / "tokens.json").write_text(json.dumps(replies) + "\n")
    return replies, on


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("build", type=Path)
    ap.add_argument("layout", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--set", action="append", default=[], help="an arm_yaml.py edit applied to both arms")
    ap.add_argument("--start-timeout", type=float, default=900.0)
    args = ap.parse_args()
    args.build, args.layout, args.out = args.build.resolve(), args.layout.resolve(), args.out.resolve()
    args.out.mkdir()
    off, off_on = run_arm(args, "off")
    auto, auto_on = run_arm(args, "auto")
    differ = [(i, next((t for t, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y))))
              for i, (x, y) in enumerate(zip(off, auto)) if x != y]
    print(f"replies {len(off)} x {TOKENS} tokens; off vs auto differ in {len(differ)}"
          + "".join(f"; reply {i} from token {t}" for i, t in differ))
    print(f"pre-queue on: off arm helpers {off_on}, auto arm helpers {auto_on}")
    ok = not differ and auto_on and all(auto_on) and not any(off_on)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
