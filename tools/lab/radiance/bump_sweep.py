#!/usr/bin/env python3
"""bump-sweep: the standing per-bump regression check, OLD against NEW, both installed releases side by side.

    bump_sweep.py --old ROOT/releases/bc-radiance-A --new ROOT/releases/bc-radiance-B --out docs/evidence/DATE-bump-sweep-A-B \
        --work-root WORK --model-root MODELS --qwen4-arm ARM.yaml

Each release root holds bin/radiance and radiance_home/bin/bc-serve; the layouts are this checkout's (a release carries none). Nothing is downloaded or extracted.

Two groups, each started fresh per slot (one server start per build per slot; a 27B layout and the Qwen4 whole-helper arm
need the same cards, so they cannot share a start):
  27b    qwen27b-tp3-long-q8 at stock power: decode-1stream (engine tok/s) then cold-8k-ttft (TTFT median), same start.
  qwen4  the Qwen4 whole-helper arm with the derived heat of the work root's store (measure_heat.py, never a hand-picked
         file): decode-multiprompt-1stream (median engine ms/step).
Slots run A B B A (OLD NEW NEW OLD). After the first pair, a group whose every workload is inside its noise band skips the
second pair. Decode and prefill are reported separately; the verdict per workload is plain (inside noise / better /
worse), never a gate. Output: sweep.json and one README.md table row per workload in --out.

The whole run takes the gpu lease once (re-executing itself under `agent-lease acquire gpu --wait`); `--dry-run` prints the
plan without a card. Stock power profile is pinned in every arm; plans and measurements stored in the work root are reused.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "qwen4-multigpu"))

#: workload id -> (metric, how the noise band is stated, band, which direction is better)
#: decode-1stream: the 27B spread of engine tok/s over repeated launches (2.2 tok/s, 2026-12-10 ABBA).
#: decode-multiprompt-1stream: launch to launch the median moved 0.03%; the band for two different builds is stated
#:   wider (0.5%) because the sweep compares builds, not launches. cold-8k-ttft: no recorded band yet; 5% until the
#:   first sweeps give one.
WORKLOADS = {
    "decode-1stream": ("decode_engine_tps", "abs", 2.2, "higher", "tok/s"),
    "cold-8k-ttft": ("ttft_ms", "pct", 5.0, "lower", "ms"),
    "decode-multiprompt-1stream": ("decode_ms_per_step", "pct", 0.5, "lower", "ms/step"),
}
GROUPS = {
    "27b": ("decode-1stream", "cold-8k-ttft"),
    "qwen4": ("decode-multiprompt-1stream",),
}
SLOT_ORDER = ("old", "new", "new", "old")


def slots(group: str) -> list[dict]:
    """The planned slots of one group, in order: A B B A. `pair` 1 is the first A/B, 2 the second."""
    return [{"group": group, "slot": i + 1, "build": b, "pair": 1 if i < 2 else 2} for i, b in enumerate(SLOT_ORDER)]


def verdict(workload: str, old: float, new: float) -> dict:
    metric, kind, band, better, unit = WORKLOADS[workload]
    delta = new - old
    delta_pct = (delta / old * 100.0) if old else float("nan")
    size = abs(delta) if kind == "abs" else abs(delta_pct)
    if size <= band:
        word = "inside noise"
    else:
        improved = delta > 0 if better == "higher" else delta < 0
        word = "better" if improved else "worse"
    return {"metric": metric, "unit": unit, "old": round(old, 3), "new": round(new, 3), "delta": round(delta, 3),
            "delta_pct": round(delta_pct, 2), "noise_band": f"{band:g}{' ' + unit if kind == 'abs' else '%'}",
            "verdict": word}


def compare(results: dict[str, dict[str, list[float]]]) -> dict[str, dict]:
    """results[workload]['old'|'new'] = the metric of each slot that ran. A workload with no slot on one side is absent."""
    out = {}
    for workload, sides in results.items():
        if sides.get("old") and sides.get("new"):
            row = verdict(workload, statistics.fmean(sides["old"]), statistics.fmean(sides["new"]))
            row["old_slots"], row["new_slots"] = sides["old"], sides["new"]
            out[workload] = row
    return out


def first_pair_inside_noise(group: str, results: dict[str, dict[str, list[float]]]) -> bool:
    """True when every workload of the group is inside its band on the first pair alone (so the second pair is skipped)."""
    rows = compare({w: {"old": sides["old"][:1], "new": sides["new"][:1]} for w, sides in results.items()
                    if w in GROUPS[group] and sides.get("old") and sides.get("new")})
    return len(rows) == len(GROUPS[group]) and all(r["verdict"] == "inside noise" for r in rows.values())


def run_group(group: str, runner) -> tuple[list[dict], dict]:
    """runner(group, build) -> {workload: metric value}; returns the executed slots and the per-workload results."""
    results = {w: {"old": [], "new": []} for w in GROUPS[group]}
    done = []
    for plan in slots(group):
        if plan["pair"] == 2 and first_pair_inside_noise(group, results):
            done.append(plan | {"skipped": "first pair inside the noise band"})
            continue
        metrics = runner(group, plan["build"])
        for workload, value in metrics.items():
            results[workload][plan["build"]].append(value)
        done.append(plan | {"metrics": metrics})
    return done, results


def readme_rows(old: str, new: str, comparison: dict) -> str:
    lines = [f"| workload | metric | {old} | {new} | delta | noise band | verdict |", "|---|---|---:|---:|---:|---|---|"]
    for workload, r in comparison.items():
        lines.append(f"| `{workload}` | {r['metric']} ({r['unit']}) | {r['old']} | {r['new']} | "
                     f"{r['delta']:+g} ({r['delta_pct']:+g}%) | {r['noise_band']} | {r['verdict']} |")
    return "\n".join(lines) + "\n"


def write_outputs(out: Path, old: str, new: str, slot_log: dict, comparison: dict, started: float) -> None:
    out.mkdir(parents=True, exist_ok=True)
    record = {"schema": "bigcherry.bump-sweep.v1", "old": old, "new": new, "order": list(SLOT_ORDER),
              "slots": slot_log, "comparison": comparison, "started_at": started,
              "bands": {w: {"metric": v[0], "kind": v[1], "band": v[2]} for w, v in WORKLOADS.items()}}
    (out / "sweep.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    note = ("Verdicts are plain readings against the stated noise band, never a gate. Slots ran A B B A "
            "(old new new old); a group whose first pair was inside the band skipped its second pair.\n")
    (out / "README.md").write_text(f"# bump-sweep {old} -> {new}\n\n" + readme_rows(old, new, comparison) + "\n" + note,
                                   encoding="utf-8")


# ---- the card side -----------------------------------------------------------------------------------------------

def arm_files(root: Path, group: str, args, scratch: Path) -> tuple[str, Path, Path]:
    """(config name, native YAML pinned to stock power on a free port, configs directory) for a release root."""
    import arm_yaml
    from bigcherry.bench import served_run
    configs = REPO / "layouts" / "radiance" / "production"
    if group == "27b":
        base, name = configs / "qwen27b-tp3-long-q8.yaml", "qwen27b-tp3-long-q8"
        sets = ["server.port=18414"]
    else:
        import measure_heat
        base, name = args.qwen4_arm, "bump-sweep-qwen4"
        model, split = measure_heat.read_arm(base)
        key = measure_heat.store_key(args.model_root / model, split)
        heat = measure_heat.heat_path(args.work_root, key)
        if not heat.is_file():
            raise SystemExit(f"no stored heat {heat}; run measure_heat.py first (the sweep never uses a hand-picked heat)")
        sets = ["server.port=18413", f"x-bigcherry.handoff.heat={heat}"]
    arm = scratch / f"{root.name}-{group}.yaml"
    arm_yaml.write_arm(base, arm, sets)
    pinned = served_run.pin_power_profile(arm, "stock", scratch / f"{root.name}-{group}-stock.yaml")
    return name, pinned, configs


def card_runner(args, roots: dict[str, Path], scratch: Path):
    from bigcherry.bench import served_run, workloads

    catalog = workloads.catalog()
    counter = {"n": 0}

    def run(group: str, build: str) -> dict[str, float]:
        root = roots[build]
        name, native, configs = arm_files(root, group, args, scratch)
        arm = served_run.Arm(build=root, config=name, native_config=native, configs=configs, model_root=args.model_root,
                             work_root=args.work_root)
        counter["n"] += 1
        folder = scratch / f"run-{counter['n']}-{build}-{group}"
        out = {}
        for attempt in range(2):   # a refused stored plan is measured again inside bc-serve (#2640); one more start is cheap
            try:
                with served_run.served(arm, folder / str(attempt), start_timeout_s=1800) as (url, _manifest):
                    for workload in GROUPS[group]:
                        metrics, _detail = workloads.execute(workload, url, REPO, catalog[workload])
                        out[workload] = float(metrics[WORKLOADS[workload][0]]["median"])
                break
            except served_run.ServeError as error:
                print(f"bump-sweep: start failed ({error}); retrying once", file=sys.stderr)
                if attempt:
                    raise
        return out

    return run


def reexec_under_lease(argv: list[str], ttl: str, est: str) -> int | None:
    if os.environ.get("BUMP_SWEEP_IN_LEASE"):
        return None
    command = ["agent-lease", "acquire", "gpu", "--ttl", ttl, "--est", est, "--purpose", "bump-sweep old vs new",
               "--wait", "--", sys.executable, str(Path(__file__).resolve()), *argv]
    return subprocess.call(command, env={**os.environ, "BUMP_SWEEP_IN_LEASE": "1"})


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", type=Path, required=True, help="installed release root of the OLD release")
    ap.add_argument("--new", type=Path, required=True, help="installed release root of the NEW release")
    ap.add_argument("--out", type=Path, required=True, help="evidence folder (sweep.json and README.md)")
    ap.add_argument("--work-root", type=Path, required=True, help="bc-serve's work root (plans, stored heats)")
    ap.add_argument("--model-root", type=Path, default=Path("/work/models"))
    ap.add_argument("--qwen4-arm", type=Path, help="native YAML of the Qwen4 whole-helper arm (its heat is replaced by the store's)")
    ap.add_argument("--groups", default="27b,qwen4", help="comma list of groups to run")
    ap.add_argument("--ttl", default="60m")
    ap.add_argument("--est", default="35m")
    ap.add_argument("--dry-run", action="store_true", help="print the slot plan and exit; no card")
    args = ap.parse_args(argv)
    groups = [g for g in args.groups.split(",") if g]
    bad = [g for g in groups if g not in GROUPS]
    if bad:
        ap.error(f"unknown group {bad}")
    if "qwen4" in groups and not args.qwen4_arm:
        ap.error("--qwen4-arm is needed for the qwen4 group")
    if args.dry_run:
        for g in groups:
            print(g, [f"{s['slot']}:{s['build']}" for s in slots(g)], "->", ", ".join(GROUPS[g]))
        return 0
    for name in ("old", "new"):
        root = getattr(args, name)
        for rel in ("bin/radiance", "radiance_home/bin/bc-serve"):
            if not (root / rel).is_file():
                ap.error(f"--{name}: {root / rel} is missing; this is not an installed release root")
    code = reexec_under_lease(argv, args.ttl, args.est)
    if code is not None:
        return code
    started = time.time()
    scratch = Path(tempfile.mkdtemp(prefix="bump-sweep-", dir=os.environ.get("TMPDIR")))
    runner = card_runner(args, {"old": args.old, "new": args.new}, scratch)
    slot_log, comparison = {}, {}
    for group in groups:
        done, results = run_group(group, runner)
        slot_log[group] = done
        comparison |= compare(results)
        write_outputs(args.out, args.old.name, args.new.name, slot_log, comparison, started)   # after every group
    print((args.out / "README.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
