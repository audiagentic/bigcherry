"""Judge a release against stored measurements. Only uncertain readings need the old build."""
import argparse
import datetime
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import comparison_builds as binaries
import comparison_records as data
import comparison_runs as live
import yaml
from bigcherry.engine_adapters.radiance_kernel_reach import read_layout
from bigcherry.hardware import lease
from bigcherry.release import layout_check
from bigcherry.release.runtime_assets import RUN_MANIFEST

S = data.SETTINGS
SHARED = ["speed", "long-prompt"]


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def members(root):
    for path in ("bin/radiance", "radiance_home/bin/bc-serve"):
        if not (root / path).is_file():
            raise FileNotFoundError(root / path)
    return {str(p.relative_to(root)): fingerprint(p) for pattern, _ in RUN_MANIFEST
            for p in root.glob(pattern) if p.is_file() and not p.name.endswith(".json")}


def choose(name, host, kernels, force):
    reasons = []
    if force:
        reasons.append(force)
    if host:
        reasons.append("host " + ", ".join(sorted(host)[:3]))
    try:
        layout = read_layout(live.PRODUCTION / f"{name}.yaml", "production")
        arches = {"*", *layout.ranks, *(h["arch"] for h in layout.topology.get("helpers", []))}
        selected = set(layout.kernels.split(","))
        # Helper workers can load their own libraries outside the engine list.
        helpers = {h["arch"] for h in layout.topology.get("helpers", [])}
        hit = [lib for lib, cards in kernels.items()
               if (lib in selected and arches & cards) or helpers & cards or ("*" in cards and helpers) or "unknown" in cards]
    except ValueError:
        hit = ["unknown reach"]
    if hit:
        reasons.append("kernel " + ", ".join(hit))
    if not reasons:
        return [], "same host and selected device code"
    checks = SHARED.copy()
    if force or hit or any("/quantizers/" in p or "/architectures/" in p for p in host):
        checks.append("quality")
    if S["layout"][name].get("switch") and (host or force):
        checks.append("switch")
    return checks, ", ".join(reasons)


def series(rows, name, key, build):
    return [r for r in rows if r["passed"] and r["layout"] == name and r["key"] == key and r["build"] != build]


def quality_losses(now, old, own_reference):
    """The scores that are worse than the old build's by more than their limit."""
    limits, lost = S["quality-limits"], set()
    if own_reference and not all("other_mean" in values for values in (now, old)):
        raise ValueError("recorded reference needs scores at the other step size")
    for prefix in (("other_",) if own_reference else ("", "other_")):
        if prefix + "mean" not in now:
            continue
        for name in ("mean", "p99"):
            if now[prefix + name] > old[prefix + name] * (1 + limits[name]):
                lost.add(prefix + name)
        if now[prefix + "top1"] < old[prefix + "top1"] - limits["top1"]:
            lost.add(prefix + "top1")
    return lost


def judge(check, drafting, history, now, run, old, new, oldest, previous=None, names=(), recorded_by=None):
    log = {"new": now, "records": [r["build"] for r in history[-5:]], "pairs": []}
    if check in ("quick", "switch", "soak"):
        # Correctness only, and the run itself fails on a lost conversation or a wrong answer; the times are recorded.
        return dict(log, drift=[], confirmed=[])
    names = {old.name, *names}
    own = [r["values"] for r in history if r["build"] in names]
    if check == "quality":
        # The score repeats, so there are no pairs: the old build's score, measured once where none is stored.
        if not own:
            log["old"] = previous if previous is not None else run(old)
            own = [log["old"]]
        log["baseline"] = {"ppl": "-", "sure_changed": "-", **own[-1]}
        log["other_step_only"] = bool(recorded_by and recorded_by in names)
        return dict(log, drift=[], confirmed=sorted(quality_losses(now, own[-1], log["other_step_only"])))
    tests = list(data.groups(check, drafting))
    values = [r["values"] for r in history]
    if data.needs_old(history, names):
        log["old"] = previous if previous is not None else run(old)
        values.append(log["old"])
    outside = data.outside(now, values, tests, S["sparse_tolerance"] if len(values) < 3 else 0)
    drift = data.drift([r["values"] for r in history] + [now], tests)
    failures = set()
    requests = {old: outside}
    if drift:
        requests.setdefault(oldest(history), set()).update(drift)
    for baseline, suspect in requests.items():
        if not suspect:
            continue
        a, b, c, d = (run(build) for build in (baseline, new, new, baseline))
        olds, news, readings = [a, d], [now, b, c], [a, b, c, d]
        if baseline == old and "old" in log:
            olds.append(log["old"])

        def apart(suspect, news, olds):
            # A loss stands only if every reading of the new build is worse than every reading of the old one.
            lost = set(suspect)
            for reading in news:
                lost &= data.outside(reading, olds, tests)
            return lost

        losses = apart(suspect, news, olds)
        if losses:
            e, f = run(baseline), run(new)
            olds.append(e)
            news.append(f)
            readings += [e, f]
            losses = apart(suspect, news, olds)
        failures.update(losses)
        log["pairs"].append({"baseline": baseline.name, "suspect": sorted(suspect), "readings": readings})
    log.update(drift=sorted(drift), confirmed=sorted(failures))
    return log


def reusable(rows, name, check, key, source):
    for row in rows:
        if (row["passed"] and row["layout"] == name and row["check"] == check
                and row["key"] == key and row["build"] == source):
            return {"measured_build": source, "key": key, "values": row["values"],
                    "accepted": row.get("accepted")}
    return None


def plan(args, rows, builds):
    before = args.carry_from or args.old
    earlier = members(before) if args.carry_from else builds[0]
    host, changes = binaries.differences(before, args.new, earlier, builds[1])
    launchers = binaries.launchers(args.launcher, changes)
    carried_id = data.digest(earlier) if args.carry_from else None
    if carried_id and not any(r["passed"] and r["build"] == carried_id for r in rows):
        raise ValueError(f"no passing measurements for {before} ({carried_id})")
    if args.format_changed:
        host.add("cache/quantizers/format")
    args.provenance = {"source": carried_id, "launchers": launchers, "changes": changes,
                       "host": sorted(host), "carried": {}}
    selected = args.layouts and args.layouts.split(",")
    if selected and set(selected) - S["layout"].keys():
        raise ValueError("unknown layout in --layouts")
    env = data.platform()
    hashes = {}
    cache = args.work_root / "comparison-model-hashes.json"
    known = json.loads(cache.read_text()) if cache.exists() else {}
    staged = data.pending(Path(os.environ.get("GATE_E_STATE", args.work_root / "gate-e-state")))
    def model(name):
        spec, = live.config(name)["models"].values()
        path = args.model_root / spec["model"]
        if path not in hashes:
            stamp = data.model_stamp(path)
            key = f"{path}:{stamp}"
            if key not in known:
                known[key] = fingerprint(path)
                if data.model_stamp(path) != stamp:
                    raise RuntimeError(f"model changed during comparison: {path.name}")
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps(known))
            hashes[path] = known[key]
            rows[:] = data.combined(rows, list(data.import_rows(staged, {stamp: hashes[path]})))
        return hashes[path]

    def settings(name, quality=False):
        return data.layout_key(yaml.safe_dump(live.config(name, quality)),
                               lambda ref: (live.ROOT / "heat" / Path(ref).name).read_bytes())

    if {p.stem for p in live.PRODUCTION.glob("*.yaml")} != set(S["layout"]):
        raise ValueError("comparison_gate.toml must cover every production layout")
    for name, spec in S["layout"].items():
        kernels = binaries.reach(changes, launchers, args.graphs, name)
        force = "--all" if args.all else "--layouts" if selected else ""
        checks, reason = choose(name, host, kernels, force)
        required = set(checks)
        if carried_id:
            checks = [*SHARED, "quality"]
            if spec.get("switch"):
                checks.append("switch")
        if selected and name not in selected:
            checks, reason = [], "quick only (--layouts)"
        elif getattr(args, "full_switch", False):
            checks, reason = ["switch"], "--full-switch"
        checks = ["quick", *checks]
        if getattr(args, "soak_27b", False) and name == "qwen27b-tp3-long-q8":
            checks.append("soak")
            if required:
                required.add("soak")
        if host or changes or force or getattr(args, "save_graphs", False):
            required.add("quick")
        print(name, reason, flush=True)
        jobs = {}
        ref = args.work_root / "references/kld" / spec["reference"] / "reference" if "reference" in spec else None
        if ref and not (ref / "kld.json").is_file():
            ref = None
        for check in checks:
            extra = {}
            if check == "quality" and ref:
                extra.update(reference={p.name: fingerprint(p) for p in ref.iterdir() if p.is_file()},
                             step=spec.get("other_step"))
            if check == "soak":
                profiles = args.work_root / "power-profiles.yaml"
                extra.update(full_context=True, stall_seconds=60, default_profile=fingerprint(profiles) if profiles.exists() else "default")
            if check == "quick":
                # The probe's filler text (the docs tree) is not part of the key: every docs change would end the series.
                extra.update(tokens=S["context_tokens"], reply=spec.get("reply_tokens", 40))
            if check == "switch":
                extra.update(away=settings(S["switch_to"]), weights=model(S["switch_to"]))
                if getattr(args, "full_switch", False):
                    extra.update(fill=S["fill_conversations"])
            if check != "speed":
                extra.update(version=S["measurement_version"])
            info = data.identity(settings(name, check == "quality"), model(name), env, check, **extra)
            if carried_id and check not in required:
                source = reusable(rows, name, check, info["key"], carried_id)
                if source:
                    args.provenance["carried"][f"{name}/{check}"] = source
                    print(" ", check, "carried from", carried_id, carried_status(source))
                    continue
                print(" ", check, "rerun: no matching passing measurement")
            history = series(rows, name, info["key"], data.digest(builds[1]))
            print("  run", check, "NOT CHECKED: no reference" if check == "quality" and not ref
                  else [r["build"] for r in history[-5:]] or "no records")
            jobs[check] = info, history
        if jobs:
            yield name, jobs, ref


def carried_status(item):
    return f"accepted {item['accepted']}" if item.get("accepted") else "PASS"


def report(args, state):
    path = args.out / "comparison.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    table = ["| Layout/check | New | Baseline or confirmation | Result |", "|---|---|---|---|"]
    for label, item in state["provenance"].get("carried", {}).items():
        table.append(f"| {label} | {item['values']} | measured on {item['measured_build']} | carried {carried_status(item)} |")
    for label, row in state["done"].items():
        baseline = row.get("baseline", row.get("pairs", []))
        note = " (other step only)" if row.get("other_step_only") else ""
        table.append(f"| {label} | {row.get('new', '-')} | {baseline} | {row['result']}{note} |")
    (args.out / "comparison.md").write_text("\n".join(table) + "\n")


def old_names(args, ids):
    """The old build in stored rows: the gate writes a digest, Gate E the release version."""
    return {ids.get("old"), args.old.name.removeprefix("bc-radiance-")}


def verdict(args, label, row):
    if not row["confirmed"]:
        return "PASS"
    return ("accepted " + args.accept[label]) if label in args.accept else "FAIL"


def requested_checks(only):
    if not only:
        return None
    return only | {"quick"} | ({"quality"} if only.intersection(SHARED) else set())


def phases(jobs):
    # Finish a layer on every layout before opening the next one.
    for phase in ({"quick"}, {"quality"}, {"soak"}, {*SHARED, "switch"}):
        for name, checks, ref in jobs:
            subset = {k: v for k, v in checks.items() if k in phase}
            if subset:
                yield name, subset, ref


def execute(args, jobs, ids, rows, store):
    # --accept is not part of the stamp: a loss can be accepted on a later run without measuring again.
    only = requested_checks(getattr(args, "checks", None))
    provenance = getattr(args, "provenance", {})
    stamp = data.digest([ids, S, provenance, getattr(args, "save_graphs", False), [(n, {c: v[0] for c, v in j.items()}) for n, j, _ in jobs]])
    path = args.out / "comparison.json"
    state = json.loads(path.read_text()) if path.exists() else {}
    if state.get("stamp") != stamp:
        state = {"stamp": stamp, "builds": ids, "provenance": provenance, "done": {}}
    done = state["done"]

    def oldest(history):
        for row in history:
            candidate = args.old.parent / ("bc-radiance-" + row["build"])
            if ((candidate / "bin/radiance").is_file() and (candidate / "radiance_home/bin/bc-serve").is_file()
                    and not layout_check.check(candidate, live.ROOT, None, True)[0]):
                return candidate
        return args.old

    names = old_names(args, ids)

    for name, checks, ref in phases(jobs):
        if set(checks) & (set(SHARED) | {"soak"}) and (not only or only.intersection([*SHARED, "soak"])):
            blocked = [f"{n}/quality" for n, group, _ in jobs if "quality" in group
                       and (f"{n}/quality" not in done or verdict(args, f"{n}/quality", done[f"{n}/quality"]) == "FAIL")]
            if blocked:
                break

        def run(build, subset, name=name, ref=ref):
            result = live.measure(args, build, name, subset, ref)
            for check in subset:
                for key, value in result[check].items():
                    if not math.isfinite(value) or value < 0 or (check != "quality" and value == 0):
                        raise ValueError(f"{name}/{check}: invalid {key}")
            return result

        pending = [c for c in checks if f"{name}/{c}" not in done and (not only or c in only)]
        batch = [c for c in pending if c in SHARED]
        initial = run(args.new, batch) if batch else {}
        sparse = [c for c in batch if data.needs_old(checks[c][1], names)]
        previous = run(args.old, sparse) if sparse else {}
        for check in pending:
            label = f"{name}/{check}"
            if check == "quality" and not ref:
                row = {"confirmed": ["NOT CHECKED: no reference"]}
            else:
                if check not in initial:
                    initial.update(run(args.new, [check]))
                row = judge(check, S["layout"][name].get("drafting"), checks[check][1], initial[check],
                            lambda root, check=check: run(root, [check])[check], args.old, args.new, oldest, previous.get(check),
                            names, S["layout"][name].get("recorded_by"))
            row["result"] = verdict(args, label, row)
            done[label] = row
            print(label, row, flush=True)
            report(args, state)
    for label, row in done.items():
        row["result"] = verdict(args, label, row)
    report(args, state)
    failed = [k for k, r in done.items() if r["result"] == "FAIL"]
    accepted = [k for k, r in done.items() if r["result"].startswith("accepted")]
    missing = [f"{n}/{c}" for n, checks, _ in jobs for c in checks if f"{n}/{c}" not in done]
    if missing:
        # Nothing is stored until every check has run.
        print("FAIL: " + ", ".join(failed) if failed else f"INCOMPLETE: not run yet: {', '.join(missing)}")
        return 1 if failed else 2
    for name, checks, _ in jobs:
        for check, (info, _) in checks.items():
            row = done[f"{name}/{check}"]
            for side in ("old", "new"):
                if side in row:
                    item = dict(info, layout=name, check=check, build=ids[side], values=row[side],
                                passed=side == "old" or not failed, date=datetime.date.today().isoformat(), source="comparison")
                    if side == "new" and row["result"].startswith("accepted "):
                        item["accepted"] = row["result"].removeprefix("accepted ")
                    if not any((r["key"], r["build"]) == (item["key"], item["build"]) and r["passed"] for r in rows):
                        rows.append(item)
    if jobs:
        data.save(store, data.combined(rows, []))
    accepted = {k: args.accept[k] for k in accepted}
    accepted.update({k: v["accepted"] for k, v in provenance.get("carried", {}).items() if v.get("accepted")})
    if accepted:
        print("Accepted", accepted)
    print("FAIL: " + ", ".join(failed) if failed else "PASS with accepted losses" if accepted else "PASS")
    return int(bool(failed))


def main(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--same-code", nargs=2, type=Path, metavar=("TESTED", "REBUILT"),
                   help="compare executable code only and exit")
    if argv[:1] == ["--same-code"] and len(argv) == 3:
        before, after = map(Path, argv[1:])
        host, kernels = binaries.differences(before, after, members(before), members(after))
        return int(bool(host or kernels))
    for key in ("new", "old", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("model", "work"):
        env = os.environ.get("BC_" + key.upper() + "_ROOT")
        p.add_argument("--" + key + "-root", type=Path, required=not env, default=env)
    override = p.add_mutually_exclusive_group()
    override.add_argument("--layouts", help="comma-separated names")
    override.add_argument("--all", action="store_true")
    p.add_argument("--carry-from", type=Path, help="earlier build of this bump with stored passing results")
    p.add_argument("--soak-27b", action="store_true", help="one full 27B context and reply under the default power profile")
    p.add_argument("--save-graphs", action="store_true", help="save candidate graph exports during quick checks")
    p.add_argument("--graphs", type=Path, help="directory of LAYOUT.json graph listings for the candidate")
    p.add_argument("--launcher", action="append", default=[], metavar="LIBRARY:KERNEL=REASON")
    p.add_argument("--format-changed", action="store_true", help="weight or cache arithmetic changed in the engine")
    p.add_argument("--accept", action="append", default=[], metavar="LAYOUT/CHECK=PLAN-ID")
    p.add_argument("--checks", help="comma-separated: run only these now; a later run with the same --out does the rest")
    p.add_argument("--full-switch", action="store_true",
                   help="fill the RAM folder and verify the newest three conversations after a switch")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if args.full_switch:
        if args.all or args.layouts or args.checks:
            p.error("--full-switch selects the switch layout and check itself")
        args.layouts, = (name for name, spec in S["layout"].items() if spec.get("switch"))
        args.checks = "switch"
    for value in args.accept:
        if not re.fullmatch(r"[\w-]+/[\w-]+=[A-Z]+[0-9]+", value):
            p.error(f"invalid acceptance {value}")
    args.accept = dict(value.split("=") for value in args.accept)
    args.checks = set(args.checks.split(",")) if args.checks else None
    if args.checks and args.checks - {*SHARED, "quick", "quality", "switch", "soak"}:
        p.error("unknown check in --checks")
    if args.launcher and not args.graphs:
        p.error("--launcher requires --graphs")
    if args.carry_from and args.layouts:
        p.error("--carry-from requires the full roster")
    for build in (args.old, args.new, args.carry_from):
        if build is None:
            continue
        failures, _ = layout_check.check(build, live.ROOT, None, True)
        if failures:
            raise ValueError(f"{build.name} settings: " + ", ".join(failures))
    rows = data.records()
    builds = [members(root) for root in (args.old, args.new)]
    ids = dict(zip(("old", "new"), map(data.digest, builds)))
    print("Power stock (27B soak uses default)" if args.soak_27b else "Power stock", args.old, args.new, ids)
    jobs = list(plan(args, rows, builds))
    names = old_names(args, ids)
    mins = 0
    only = requested_checks(args.checks)
    for _, checks, ref in jobs:
        chosen = [c for c in checks if not only or c in only]
        shared = [c for c in chosen if c in SHARED]
        mins += (20 * ("soak" in chosen) + 3 * ("quick" in chosen) + 8 * bool(shared)
                 + 6 * ("quality" in chosen and ref is not None)
                 + (25 if args.full_switch else 10) * ("switch" in chosen)
                 + 5 * any(data.needs_old(checks[c][1], names) for c in shared))
    print(f"Estimated {mins} minutes plus 15 per confirmation")
    if args.dry_run:
        return 0
    if not jobs:
        args.out.mkdir(parents=True, exist_ok=True)
        return execute(args, jobs, ids, rows, data.STORE)
    # Planned first, without a card: the weights are hashed here and the leased run reads the stored hashes.
    if not lease.held_by_this_process("gpu"):
        if os.environ.get("COMPARISON_LEASE"):
            raise RuntimeError("GPU lease not held")
        ttl, estimate = ("50m", "40m") if args.full_switch else ("4h", "2h")
        return subprocess.call(["agent-lease", "acquire", "gpu", "--ttl", ttl, "--est", estimate, "--wait",
                                "--purpose", "Radiance comparison gate", "--", sys.executable, __file__, *argv],
                               env={**os.environ, "COMPARISON_LEASE": "1"})
    args.out.mkdir(parents=True, exist_ok=True)
    return execute(args, jobs, ids, rows, data.STORE)


if __name__ == "__main__":
    try:
        code_out = main(sys.argv[1:])
    except (Exception, SystemExit) as exc:
        if isinstance(exc, SystemExit) and not exc.code:
            raise
        print(f"FAIL: {exc}")
        code_out = 1
    sys.exit(code_out)
