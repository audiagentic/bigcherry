#!/usr/bin/env python3
"""Prepare a matched 2x2 IQ8R TP2 experiment; never start an engine.

The only axes are native whole-expert placement and R9700 helper presence.
Keep these files outside the shipped serving-config catalogue.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--model", required=True, help="Model path relative to the model root")
    parser.add_argument("--heat", type=Path, help="Qwen4 model's measured heat seed")
    parser.add_argument("--heat-from-store", type=Path, metavar="WORK_ROOT",
                        help="use the heat measure_heat.py stored in this work root for the model and split")
    parser.add_argument("--model-root", type=Path, default=Path("/work/models"), help="with --heat-from-store")
    parser.add_argument("--split", required=True, help="native expert counts in rank order")
    parser.add_argument("--host-pool-mib", type=int, required=True)
    parser.add_argument("--helper-budget-mib", type=int, help="optional measured helper budget for both helper arms")
    parser.add_argument("--helper-small-rows", type=int, help="measured helper small-lane rows for helper arms")
    parser.add_argument("--histogram-off", action="store_true", help="disable helper histogram explicitly")
    parser.add_argument("--expected-heat-sha256", help="refuse a different measured heat seed")
    parser.add_argument("--depth", type=int, choices=(3, 7), default=3)
    parser.add_argument("--context", type=int, default=65536)
    args = parser.parse_args()
    try:
        counts = [int(part) for part in args.split.split(",")]
    except ValueError:
        parser.error("--split must contain integer counts")
    if len(counts) != 2 or any(c <= 0 for c in counts):
        parser.error("--split must contain two positive counts; the native engine validates the model geometry")
    if args.context <= 0 or args.host_pool_mib < 0 or (
        args.helper_budget_mib is not None and args.helper_budget_mib <= 0
    ) or (
        args.helper_small_rows is not None and args.helper_small_rows <= 0
    ):
        parser.error("invalid context, helper rows or budget")
    if (args.heat is None) == (args.heat_from_store is None):
        parser.error("give exactly one of --heat and --heat-from-store")
    if args.heat_from_store is not None:
        import measure_heat
        stored = measure_heat.heat_path(
            args.heat_from_store,
            measure_heat.store_key(args.model_root / args.model, ",".join(map(str, counts))))
        if not stored.is_file():
            parser.error(f"no stored heat at {stored}; run measure_heat.py first")
        args.heat = stored
    heat = args.heat.resolve(strict=True)
    if not heat.is_file() or heat.stat().st_size == 0:
        parser.error("heat must be a nonempty file")
    heat_sha256 = hashlib.sha256(heat.read_bytes()).hexdigest()
    if args.expected_heat_sha256 is not None and (
        re.fullmatch(r"[0-9a-fA-F]{64}", args.expected_heat_sha256) is None
        or args.expected_heat_sha256.lower() != heat_sha256
    ):
        parser.error("heat seed SHA256 does not match the expected receipt")
    args.output.mkdir(parents=True, exist_ok=False)
    split = ",".join(map(str, counts))
    for whole in (False, True):
        for helper in (False, True):
            name = ("whole" if whole else "width") + ("-helper" if helper else "-local")
            model_split = f"    expert-split: {json.dumps(split)}\n" if whole else ""
            helper_section = ""
            if helper:
                budget = "" if args.helper_budget_mib is None else f", budget-mib: {args.helper_budget_mib}"
                handoff = [f"heat: {json.dumps(str(heat))}", "heat-form: counts", "histogram-period-s: 1"]   # a measured seed holds raw counts
                if args.histogram_off:
                    handoff.append('histogram: "off"')
                if args.helper_small_rows is not None:
                    handoff.append(f"small-rows: {args.helper_small_rows}")
                helper_section = (
                    '  helpers:\n'
                    f'    - {{arch: "gfx1201", count: 1, placement: "head"{budget}}}\n'
                    f'  handoff: {{{", ".join(handoff)}}}\n'
                )
            text = f"""cards: [0, 1]
server:
  host: 127.0.0.1
  port: 36080
  kernels: libexchange_gfx11,libexchange,libr4d-bc,libr3d-bc,libgeneric_gfx11,libgeneric,libr3d,libref
models:
  qwen4:
    model: {json.dumps(args.model)}
    tp: 2
    tp-wire: exact
    max-model-len: {args.context}
    max-num-seqs: 4
    placement: expert_tiered
    kv-cache-dtype: i8
    num-speculative-tokens: {args.depth}
    ngram-placement: ram
    prefix-resume: nearest
    rope-scaling: none
    reasoning-effort-map: high=xhigh,max=xhigh
    p2p: "off"
{model_split}x-bigcherry:
  schema: 1
  description: "Qwen4 IQ8R experimental {name}; not a production config"
  ranks:
    - {{arch: "gfx1100", count: 2}}
  memory: {{host-pool-mib: {args.host_pool_mib}, host-kv-mib: 0}}
{helper_section}"""
            (args.output / f"{name}.yaml").write_text(text, encoding="utf-8")
    receipt = {
        "model": args.model,
        "heat": str(heat),
        "heat_sha256": heat_sha256,
        "histogram_off": args.histogram_off,
        "helper_small_rows": args.helper_small_rows,
        "expert_split": split,
        "depth": args.depth,
        "context": args.context,
        "host_pool_mib": args.host_pool_mib,
        "helper_budget_mib": args.helper_budget_mib,
        "arms": ["width-local", "whole-local", "width-helper", "whole-helper"],
    }
    (args.output / "arms.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
