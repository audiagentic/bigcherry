#!/usr/bin/env python3
"""A/B rad-kbench runner and card-free report comparator.

The caller must hold the GPU lease while invoking run; this tool never
acquires/releases it. Timing-only runs DO NOT check correctness.
"""
from __future__ import annotations

import argparse
import hashlib
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from lab.radiance import kbench_evidence
from lab.radiance import kbench_step
from lab.radiance.kbench_statistics import (
    BLOCK_ORDERS, _aa_bound_rank, _bootstrap_mean_bounds, _check_levels,
    aa_calibration, block_windows, paired_verdict,
)
from bigcherry.build import builds

SPEED = "op kernel library geometry device_us host_us min p90 n ci mhz operands notes".split()
CORRECT = "op kernel library domain geometry tuned n verdict rel_l2 tol".split()
ENV_BASE = ("PATH", "HOME", "LD_LIBRARY_PATH", "ROCM_PATH", "HIP_PATH")

def sha256_file(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def report_fixture(path):
    """Require identical single-fixture provenance in standalone comparison."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    matches = [line for line in lines if line.startswith("- fixture: ")]
    if len(matches) != 1 or " case(s) recorded " not in matches[0] or " from " not in matches[0]:
        raise ValueError("report requires one well-formed recorded fixture")
    return matches[0]



def section(text, title, headings):
    lines = text.splitlines()
    indices = [i for i, l in enumerate(lines) if l == "## " + title]
    if len(indices) != 1:
        raise ValueError("missing or duplicated " + title + " section")
    start = indices[0] + 1
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("## ")), len(lines))
    block = lines[start:end]
    def cells(line):
        return [s.strip().strip(chr(96)) for s in line.strip().strip("|").split("|")]
    headers = [i for i, line in enumerate(block) if line.startswith("| op | kernel |")
               and [x.lower().replace(" ", "_").replace("±%", "ci").replace("mhz", "mhz")
                    for x in cells(line)] == headings]
    if len(headers) != 1:
        raise ValueError(title + " table header does not match pinned report format")
    h = headers[0]
    if h + 1 >= len(block) or len(cells(block[h+1])) != len(headings) or any(
        not re.fullmatch(r":?-{3,}:?", s) for s in cells(block[h+1])
    ):
        raise ValueError(title + " table separator malformed")
    result = []
    for line in block[h+2:]:
        if not line.startswith("|"):
            if result:
                break
            continue
        if not line.endswith("|") or len(cells(line)) != len(headings):
            raise ValueError(title + " malformed data row")
        result.append(dict(zip(headings, cells(line))))
    if not result:
        raise ValueError(title + " table empty")
    return result


def number(value, description, positive=False):
    if value == "-":
        return None
    try:
        n = float(value)
    except ValueError as exc:
        raise ValueError("invalid " + description + ": " + value) from exc
    if not math.isfinite(n) or n < 0 or (positive and n == 0):
        raise ValueError("out-of-range " + description + ": " + value)
    return n


def geometry(value):
    tokens = value.split()
    if not tokens or any(t.count("=") != 1 or not all(t.split("=", 1)) for t in tokens):
        raise ValueError("malformed geometry: " + value)
    fields = kbench_step.params_of(value)
    if len(fields) != len(tokens):
        raise ValueError("duplicated geometry key: " + value)
    keys = [k for k in kbench_step.SIZE_KEYS if k in fields]
    if len(keys) > 1:
        raise ValueError("multiple step keys: " + value)
    size_key = keys[0] if keys else ""
    try:
        size = int(fields.pop(size_key)) if size_key else None
    except ValueError as exc:
        raise ValueError("non-integer step: " + value) from exc
    if size is not None and size < 0:
        raise ValueError("negative step size")
    return tuple(sorted(fields.items())), size_key, size


def ident(row):
    return (row["op"], row["kernel"], row["library"], *geometry(row["geometry"]))


def casekey(row):
    # Kernel family is exact selected kernel identity; NO heuristic cross-library
    # name guessing. Any different family remains explicitly unmatched.
    return row["op"], row["kernel"], *geometry(row["geometry"]), row["operands"]


def key_object(k):
    return dict(op=k[0], kernel_family=k[1], geometry=dict(k[2]),
                step_key=k[3], step=k[4], operands=k[5])


def parse_report(path):
    path = Path(path)
    data = path.read_text(encoding="utf-8")
    speed = section(data, "Speed", SPEED)
    correct = section(data, "Correctness", CORRECT)
    by_correct = {}
    for row in correct:
        key = ident(row)
        if key in by_correct:
            raise ValueError("ambiguous tuned/correctness case: " + str(key))
        status = row["verdict"].replace("**", "").replace(" (synth w)", "")
        if status not in ("ok", "timed", "vacuous", "FAIL"):
            raise ValueError("unknown correctness verdict: " + status)
        by_correct[key] = dict(verdict=status,
                               rel_l2=number(row["rel_l2"], "rel_l2"),
                               tolerance=number(row["tol"], "tolerance"))
    # Reuse kbench_step's timing extraction, not its logic cloned here.
    parsed = kbench_step.report_rows(str(path))
    expected = Counter((r["op"], r["kernel"], geometry(r["geometry"])[0],
                        geometry(r["geometry"])[2], float(r["device_us"]))
                       for r in speed if r["device_us"] != "-")
    found = Counter((op, kernel, tuple(sorted(params.items())), size, us)
                    for op, kernel, params, size, us in parsed)
    if expected != found:
        raise ValueError("report incompatible with kbench_step.report_rows")
    cases = {}
    for row in speed:
        source = ident(row)
        if source not in by_correct:
            raise ValueError("speed row lacks correctness verdict: " + str(source))
        key = casekey(row)
        if key in cases:
            raise ValueError("ambiguous duplicate kernel/geometry/operand shape: " + str(key))
        us = number(row["device_us"], "device us", positive=True)
        if us is None and row["host_us"] != "-":
            number(row["host_us"], "host us", positive=True)
        cases[key] = dict(us=us, library=row["library"], **by_correct[source])
    # Failed, skipped and untimed correctness cases may have no Speed row.
    # Keep them visible with an explicitly unknown footprint, never invent a time.
    unreported = set(by_correct) - {ident(r) for r in speed}
    for source in sorted(unreported):
        op, kernel, library, geom, size_key, size = source
        key = (op, kernel, geom, size_key, size, "unknown (not in Speed)")
        if key in cases:
            raise ValueError("ambiguous untimed correctness case: " + str(key))
        cases[key] = dict(us=None, library=library, **by_correct[source])
    if not any(v["us"] is not None for v in cases.values()):
        raise ValueError("no device timings")
    return cases


def margin(record):
    if record["rel_l2"] is None or record["tolerance"] is None:
        return None
    return record["tolerance"] - record["rel_l2"]


def graph_calls(graph, cases, rows, layers, draft_passes):
    instances = kbench_step.graph_instances(str(graph))
    if not instances:
        raise ValueError("empty graph")
    calls = Counter()
    missing = []
    for op, params, names in instances:
        cls = kbench_step.classify(names, layers)
        if cls == "vision":
            continue
        options = [key for key, row in cases.items()
                   if key[0] == op and row["us"] is not None
                   and all(dict(key[2]).get(p) == value for p, value in params.items())
                   and key[4] is not None and key[4] <= rows]
        if not options:
            missing.append(dict(op=op, geometry=params, cls=cls))
            continue
        max_size = max(key[4] for key in options)
        chosen = [key for key in options if key[4] == max_size]
        if len(chosen) != 1:
            raise ValueError("ambiguous graph instance: " + op + " " + str(params))
        calls[chosen[0]] += draft_passes if cls == "mtp" else 1
    return calls, missing


def compare(a, b, again=None, calls=None):
    shared = sorted(a.keys() & b.keys())
    groups = defaultdict(lambda: dict(a_us=0., b_us=0., cases=0, calls=0,
                                      invalid=0, unverified=0, noise_missing=0))
    rows = []
    for k in shared:
        left, right = a[k], b[k]
        us_a, us_b = left["us"], right["us"]
        ratio = us_b / us_a if us_a is not None and us_b is not None else None
        spread = None
        if again is not None and k in again and again[k]["us"] is not None and us_a is not None:
            spread = abs(math.log(again[k]["us"] / us_a))
        valid = (left["verdict"] not in ("FAIL", "vacuous")
                 and right["verdict"] not in ("FAIL", "vacuous")
                 and all(margin(r) is None or margin(r) >= 0 for r in (left, right)))
        checked = left["verdict"] == right["verdict"] == "ok"
        if not valid:
            status = "invalid"
        elif ratio is None:
            status = "untimed"
        elif again is not None and spread is None:
            status = "noise-unavailable"
        elif spread is not None and abs(math.log(ratio)) <= spread:
            status = "indistinguishable"
        elif not checked:
            status = "unverified"
        elif ratio < 1:
            status = "B faster"
        elif ratio > 1:
            status = "A faster"
        else:
            status = "equal"
        weight = (calls.get(k, 0) if calls is not None else 1)
        rows.append(dict(**key_object(k), a_us=us_a, b_us=us_b,
                         ratio_b_over_a=ratio, a_margin=margin(left), b_margin=margin(right),
                         a_verdict=left["verdict"], b_verdict=right["verdict"],
                         noise_log_spread=spread, status=status, calls_per_step=weight))
        g = groups[k[0]]
        if not valid:
            g["invalid"] += 1
        elif ratio is not None and weight:
            g["a_us"] += us_a * weight
            g["b_us"] += us_b * weight
            g["cases"] += 1
            g["calls"] += weight
            g["unverified"] += not checked
            g["noise_missing"] += again is not None and spread is None
    summaries = {op: dict(**g, ratio_b_over_a=(g["b_us"]/g["a_us"] if g["a_us"] else None))
                 for op, g in sorted(groups.items())}
    def unmatched(keys, side):
        return [dict(**key_object(k), us=side[k]["us"], verdict=side[k]["verdict"])
                for k in sorted(keys)]
    return dict(cases=rows, summaries=summaries,
                weighting="graph calls per step" if calls is not None else "equal calls per case",
                only_a=unmatched(a.keys()-b.keys(), a),
                only_b=unmatched(b.keys()-a.keys(), b),
                noise_only_a=unmatched(a.keys()-again.keys(), a) if again is not None else [],
                noise_only_again=unmatched(again.keys()-a.keys(), again) if again is not None else [])


def fmt(x, precision=3):
    return "-" if x is None else f"{x:.{precision}f}"


def markdown(result):
    lines = ["# Kernel A/B report", "",
             "Weighting: " + result["weighting"] + ". B/A < 1 means B is faster.",
             "Timing-only verdicts are unverified. Negative correctness margins or FAIL/vacuous are not wins.",
             "Noise is the per-case absolute log ratio of A-again/A, not a fixed threshold.",
             "", "| op | kernel family | geometry | operand bytes | A us | B us | B/A | A margin | B margin | A verdict | B verdict | noise log spread | status |",
             "|---|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---|"]
    for r in result["cases"]:
        geom = dict(r["geometry"])
        if r["step_key"]:
            geom[r["step_key"]] = str(r["step"])
        display = " ".join(f"{k}={v}" for k, v in sorted(geom.items()))
        lines.append("| " + " | ".join(map(str, [
            r["op"], r["kernel_family"], display, r["operands"], fmt(r["a_us"]),
            fmt(r["b_us"]), fmt(r["ratio_b_over_a"]), fmt(r["a_margin"], 6),
            fmt(r["b_margin"], 6), r["a_verdict"], r["b_verdict"],
            fmt(r["noise_log_spread"], 6), r["status"]])) + " |")
    lines += ["", "## Op-family summary", "",
              "| family | weighted B/A | cases | calls/step | unchecked cases | invalid cases | missing noise |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for op, s in result["summaries"].items():
        lines.append(f"| {op} | {fmt(s['ratio_b_over_a'])} | {s['cases']} | {s['calls']} | "
                     f"{s['unverified']} | {s['invalid']} | {s['noise_missing']} |")
    for key, label in (("only_a","Only A"),("only_b","Only B"),
                       ("noise_only_a","Only A vs A-again"),
                       ("noise_only_again","Only A-again vs A")):
        lines += ["", f"## {label} ({len(result[key])})", ""]
        for r in result[key]:
            lines.append(f"- {r['op']} / {r['kernel_family']} / {r['geometry']} / "
                         f"{r['step_key']}={r['step']} / {r['operands']}: {fmt(r['us'])} us "
                         f"({r['verdict']})")
        if not result[key]:
            lines.append("None.")
    for key, label in (("missing_ops_a", "Missing ops on A"),
                       ("missing_ops_b", "Missing ops on B")):
        if key in result:
            lines += ["", f"## {label} ({len(result[key])})", ""]
            lines.extend("- " + op for op in result[key])
            if not result[key]:
                lines.append("None.")
    if "graph_unmatched" in result:
        lines += ["", f"## Unmatched graph instances ({len(result['graph_unmatched'])})", ""]
        lines.extend("- " + str(r) for r in result["graph_unmatched"])
        if not result["graph_unmatched"]:
            lines.append("None.")
    return "\n".join(lines) + "\n"


def resolve_sides(sides_path):
    sides = json.loads(sides_path.read_text(encoding="utf-8"))
    if not isinstance(sides, dict) or set(sides) != {"a", "b"}:
        raise ValueError("side JSON must have exactly a and b")
    seen = set()
    resolved = {}
    for label in ("a", "b"):
        side = sides[label]
        if (not isinstance(side, dict) or not isinstance(side.get("name"), str)
                or not re.fullmatch(r"[a-zA-Z0-9_-]+", side["name"])
                or side["name"] in seen):
            raise ValueError("sides must have unique safe names")
        name = side["name"]
        seen.add(name)
        if bool(side.get("radiance_home")) == bool(side.get("build_dir")):
            raise ValueError("specify exactly one of radiance_home/build_dir")
        if side.get("build_dir"):
            build = Path(side["build_dir"]).resolve()
            home, binary = build / "radiance_home", build / "bin/rad-kbench"
        else:
            home = Path(side["radiance_home"]).resolve()
            binary = home / "bin/rad-kbench"
        if not home.is_dir() or not binary.is_file():
            raise ValueError("home/binary missing for " + name)
        kernels = side.get("kernels")
        if isinstance(kernels, list) and kernels and all(isinstance(k, str) and k for k in kernels):
            kernels = ":".join(kernels)
        if not isinstance(kernels, str) or not kernels or not all(kernels.split(":")):
            raise ValueError("invalid kernel library list")
        overrides = side.get("env", {})
        if not isinstance(overrides, dict) or any(
            not isinstance(k, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", k)
            or not isinstance(v, str) for k, v in overrides.items()
        ):
            raise ValueError("env must be a mapping of environment strings")
        if "HIP_VISIBLE_DEVICES" in overrides or "RADIANCE_HOME" in overrides:
            raise ValueError("HIP_VISIBLE_DEVICES/RADIANCE_HOME controlled by runner")
        # Every selected library is hashed in order: the configuration the
        # manifest binds on resume must change when a library's bytes change,
        # or a swapped-in libr3.so would resume with zero executions.
        libraries = []
        for lib in kernels.split(":"):
            lib_path = home / "kernels" / (lib + ".so")
            if not lib_path.is_file():
                raise ValueError("selected library missing for " + name + ": " + lib)
            libraries.append([lib, sha256_file(lib_path)])
        resolved[label] = dict(name=name, kernels=kernels, env=overrides,
                               home=str(home), binary=str(binary),
                               binary_sha256=sha256_file(binary), libraries=libraries)
    return resolved


def validate_ops(ops):
    if not ops or any(not isinstance(op, str) or not re.fullmatch(
            r"[A-Za-z0-9_][A-Za-z0-9_.+-]*", op) for op in ops):
        raise ValueError("ops must be nonempty safe single path components")
    if len(set(ops)) != len(ops):
        raise ValueError("duplicate --op is not allowed")


def report_path(out, name, op):
    return out / name / (op + ".report.md")


def _execution_case_plan(args, sides, ops):
    path = getattr(args, "case_plan", None)
    if path is None:
        return None
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) - {"a", "b"}:
        raise ValueError("case plan must map side labels a/b to op case lists")
    result = {}
    fields = {"op", "kernel_family", "geometry", "step_key", "step", "operands"}
    for label, side in sides.items():
        by_op = raw.get(label)
        if not isinstance(by_op, dict):
            raise ValueError("case plan lacks side " + label)
        result[side["name"]] = {}
        for op in ops:
            cases = by_op.get(op)
            if (not isinstance(cases, list) or not cases or any(
                    not isinstance(c, dict) or set(c) != fields or c["op"] != op
                    for c in cases)):
                raise ValueError("case plan lacks complete cases for " + label + "/" + op)
            normalized = sorted(cases, key=lambda c: json.dumps(c, sort_keys=True))
            if len({json.dumps(c, sort_keys=True) for c in cases}) != len(cases):
                raise ValueError("case plan has duplicate cases for " + label + "/" + op)
            result[side["name"]][op] = normalized
        if label == "a" and getattr(args, "repeat_a", False):
            result[side["name"] + ".again"] = result[side["name"]]
    return result


def _expected_execution_cases(manifest, name, op):
    plan = manifest.get("configuration", {}).get("expected_cases")
    return plan.get(name, {}).get(op) if isinstance(plan, dict) else None


def run_configuration(args, sides, ops, max_cases):
    if not args.fixture.is_file():
        raise ValueError("fixture missing")
    if not args.device:
        raise ValueError("--device required")
    if not math.isfinite(args.timeout_s) or args.timeout_s <= 0:
        raise ValueError("--timeout-s must be finite and positive")
    validate_ops(ops)
    if max_cases is not None and max_cases <= 0:
        raise ValueError("--max-cases must be positive")
    return dict(expected_cases=_execution_case_plan(args, sides, ops),
                fixture=str(args.fixture.resolve()),
                fixture_sha256=sha256_file(args.fixture),
                ops=ops, sides=sides, repeat_a=getattr(args, "repeat_a", False),
                hip_visible_devices=args.device,
                seed=args.seed, max_cases=max_cases,
                bench_warm_ms=args.bench_warm_ms, bench_reps=args.bench_reps,
                bench_flush_mib=args.bench_flush,
                gpu_lease="caller holds GPU lease; tool never takes/releases it")


def prepare_manifest(args, configuration, paths):
    """Create or load the run manifest, binding resume on the FULL configuration.

    Intentional fail-closed resume change (independent review, H01/H03): the
    configuration now carries every selected library's ordered sha256 digest
    as well as the binary and fixture digests, and a receipt is reusable only
    when bound to the current binary/libraries/fixture and to the exact case
    set of its own attempt (per-attempt report/log destinations, earlier
    attempts preserved). Manifests or artifacts from before this change are
    refused with 'refuse mixed resume' rather than silently reused; the v1
    parse/compare report formats are unchanged.
    """
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "run.json"
    if manifest_path.exists():
        if not args.resume:
            raise ValueError("run.json exists; use --resume or choose a clean output")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("configuration") != configuration:
            raise ValueError("run.json configuration differs; refuse mixed resume")
        if not isinstance(manifest.get("executions"), list):
            raise ValueError("run.json executions malformed")
        manifest.setdefault("skipped", [])
    else:
        manifest = dict(configuration=configuration, executions=[], skipped=[])
    if not args.resume and any(path.exists() for path in paths):
        raise ValueError("report destination already exists; use --resume")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def save_manifest(out, manifest):
    (out / "run.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                  encoding="utf-8")


def output_text(value):
    if value is None:
        return ""
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value


def _evidence_bundle_dir(out_dir, args):
    return out_dir / "evidence" / args.emit_evidence


def _run_evidence_plan(args, configuration):
    return dict(version=1, run_id=args.emit_evidence, level="L1",
                evidence_scope="process execution only; not correctness qualification",
                configuration=configuration,
                argv=getattr(args, "_cli_argv", []))


def _evidence_record_cell(evidence, record, report):
    evidence.add_progress(record)
    evidence.add_cell(dict(name=record["name"], op=record["op"],
                           status=record["status"],
                           exit_code=record["exit_code"],
                           wall_time_s=record["wall_time_s"]))
    if report.is_file():
        evidence.add_raw(report, name=record["name"] + "." + report.name)


def _report_files(path):
    return sorted(path.glob("*.report.md")) if path.is_dir() else [path]


def _evidence_compare(args, result, provenances, graph_unmatched):
    files = (_report_files(args.a) + _report_files(args.b)
             + (_report_files(args.again) if args.again else []))
    plan = dict(version=1, run_id=args.emit_evidence, level="L1",
                fixture_provenance_sha256=hashlib.sha256(provenances[0].encode("utf-8"))
                .hexdigest(),
                ops=sorted(result["summaries"]),
                expected_ops=sorted(set(result["summaries"])
                                    | set(result["missing_ops_a"])
                                    | set(result["missing_ops_b"])),
                weighting=result["weighting"],
                argv=getattr(args, "_cli_argv", []))
    evidence = kbench_evidence.EvidenceRun(_evidence_bundle_dir(args.out.parent,
                                                                args), plan)
    for row in result["cases"]:
        evidence.add_cell(row)
    for row in result["only_a"]:
        evidence.add_cell(dict(row, status="missing-b"))
    for row in result["only_b"]:
        evidence.add_cell(dict(row, status="missing-a"))
    for index, path in enumerate(files):
        # Arm directories commonly contain identical report basenames.
        evidence.add_raw(path, name=f"{index}.{path.name}")
    lines = ["weighting: " + result["weighting"]]
    for op, group in sorted(result["summaries"].items()):
        lines.append(f"- {op}: cases={group['cases']} invalid={group['invalid']} "
                     f"unverified={group['unverified']} "
                     f"noise_missing={group['noise_missing']} "
                     f"ratio_b_over_a={fmt(group['ratio_b_over_a'])}")
    if graph_unmatched:
        lines.append("graph_unmatched: " + ", ".join(graph_unmatched))
    missing = (result["missing_ops_a"] or result["missing_ops_b"]
               or result["only_a"] or result["only_b"] or graph_unmatched
               or result.get("noise_only_a") or result.get("noise_only_again")
               or evidence.failed_cells or not result["cases"])
    evidence.complete("nonpass" if missing else "pass", lines,
                      manifest_extra=dict(
                          missing_ops_a=result["missing_ops_a"],
                          missing_ops_b=result["missing_ops_b"]))


def evidence_command(args):
    problems = kbench_evidence.verify_run(args.run_dir)
    if args.verify:
        if problems:
            print("\n".join("kbench_ab evidence: " + p for p in problems),
                  file=sys.stderr)
            return 1
        print(args.run_dir / kbench_evidence.SUMS_NAME)
        return 0
    if args.compact:
        if not args.out:
            raise ValueError("evidence --compact requires --out")
        receipt = kbench_evidence.compact_record(args.run_dir, args.out)
        print(receipt)
        return 1 if problems else 0
    raise ValueError("evidence: pass --verify or --compact")


def budget_command(args):
    plan = kbench_evidence.load_json(args.plan)
    probe = kbench_evidence.load_json(args.probe) if args.probe else None
    history = kbench_evidence.load_json(args.history) if args.history else None
    power = kbench_evidence.load_json(args.power) if args.power else None
    estimate = kbench_evidence.estimate_budget(plan, probe=probe,
                                               history=history, power=power)
    kbench_evidence.atomic_write(args.out,
                                 json.dumps(estimate, indent=2, sort_keys=True) + "\n")
    kwh = estimate["kwh"]
    print(f"{estimate['status']}: wall {estimate['wall_minutes']:.2f} min, "
          f"bdf {estimate['bdf_minutes']:.2f} min, "
          + (f"kWh {kwh['low']:.6f}-{kwh['high']:.6f} ({kwh['source']})"
             if kwh else "kWh unknown"))
    return 0


def execute_op(args, side, op, report, manifest, max_cases):
    """One fresh-process attempt, writing to per-attempt destinations.

    The subprocess is pointed at a brand-new report/log path under
    <side>/attempts/attempt-N/ so a zero exit that writes nothing can never
    bless a stale file, and retries never overwrite earlier attempt bytes.
    The canonical <side>/<op>.report.md is copied only from a validated
    attempt (exit 0, nonempty, well-formed fixture, parseable with a named
    case set); the record binds the attempt to the current binary, ordered
    selected-library digests, fixture digest and exact cases.
    """
    attempt = 1 + sum(1 for r in manifest["executions"]
                      if r.get("name") == side["name"] and r.get("op") == op)
    report.parent.mkdir(parents=True, exist_ok=True)
    attempt_dir = report.parent / "attempts" / ("attempt-" + str(attempt))
    # An interrupted child may have written bytes before a record was saved.
    # Never point the next child at an occupied destination, even then.
    while any((attempt_dir / (op + suffix)).exists()
              for suffix in (".report.md", ".stdout.log", ".stderr.log")):
        attempt += 1
        attempt_dir = report.parent / "attempts" / ("attempt-" + str(attempt))
    attempt_dir.mkdir(parents=True, exist_ok=True)
    attempt_report = attempt_dir / (op + ".report.md")
    cmd = [side["binary"], "--fixture", str(args.fixture.resolve()),
           "--home", side["home"], "--kernels", side["kernels"],
           "--op", op, "--timing-only", "--cache-dir", str(report.parent.resolve() / "kbench-cache")]
    for flag, value in (("--seed", args.seed), ("--max-cases", max_cases),
                        ("--bench-warm-ms", args.bench_warm_ms),
                        ("--bench-reps", args.bench_reps),
                        ("--bench-flush", args.bench_flush)):
        if value is not None:
            cmd += [flag, str(value)]
    cmd += ["--report", str(attempt_report)]
    env = {key: os.environ[key] for key in ENV_BASE if key in os.environ}
    env.update(side["env"])
    # Radiance 2.6.0 stamps its queue packets only with queue profiling on; without it rad-kbench withholds every timing.
    env.update(HIP_VISIBLE_DEVICES=args.device, RADIANCE_HOME=side["home"], RADIANCE_AQL_PROFILE="1")
    started_at = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()
    timed_out = False
    try:
        completed = subprocess.run(cmd, env=env, capture_output=True,
                                   text=True, check=False, timeout=args.timeout_s)
        exit_code = completed.returncode
        stdout, stderr = completed.stdout, completed.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        exit_code, stdout, stderr = None, exc.stdout, exc.stderr
    except OSError as exc:
        exit_code, stdout, stderr = 127, "", str(exc)
    elapsed = time.monotonic() - start
    outlog = attempt_dir / (op + ".stdout.log")
    errlog = attempt_dir / (op + ".stderr.log")
    outlog.write_text(output_text(stdout), encoding="utf-8")
    errlog.write_text(output_text(stderr), encoding="utf-8")
    status = "timed_out" if timed_out else "failed"
    reason = ("timed out after " + str(args.timeout_s) + " s"
              if timed_out else "exit code " + str(exit_code))
    fixture_line = None
    cases = None
    if not timed_out and exit_code == 0:
        if not attempt_report.is_file() or attempt_report.stat().st_size == 0:
            reason = "exit 0 without a new report at the attempt destination"
        else:
            try:
                fixture_line = report_fixture(attempt_report)
                parsed_cases = parse_report(attempt_report)
                cases = sorted((key_object(k) for k in parsed_cases),
                               key=lambda c: json.dumps(c, sort_keys=True))
                expected = _expected_execution_cases(manifest, side["name"], op)
                if expected is not None and cases != expected:
                    raise ValueError("report differs from registered expected cases")
                convergence = convergence_receipt(attempt_report)
            except ValueError as exc:
                reason = "attempt report invalid: " + str(exc)
            else:
                status = "ok"
                reason = None
    record = dict(name=side["name"], op=op, kernels=side["kernels"],
                  command=cmd, env=env,
                  binary_sha256=side["binary_sha256"],
                  libraries=side["libraries"],
                  fixture_sha256=sha256_file(args.fixture),
                  attempt=attempt, attempt_report=str(attempt_report),
                  wall_time_s=elapsed, started_at=started_at, exit_code=exit_code,
                  timed_out=timed_out, timeout_s=args.timeout_s, status=status,
                  report=str(report), stdout=str(outlog), stderr=str(errlog))
    if reason:
        record["reason"] = reason
    if status == "ok":
        record["report_sha256"] = sha256_file(attempt_report)
        record["fixture_line"] = fixture_line
        record["cases"] = cases
        # The checked/timer status of this exact report is part of the
        # receipt: resume re-derives it from the canonical bytes and refuses
        # a report whose per-case convergence changed.
        record["convergence"] = convergence
        # Bless the canonical destination with this invocation's bytes only.
        Path(report).write_bytes(attempt_report.read_bytes())
    else:
        record["report_sha256"] = None
        record["fixture_line"] = None
        record["cases"] = None
        record["convergence"] = None
    manifest["executions"].append(record)
    save_manifest(args.out, manifest)
    # One complete TSV record per finished invocation, flushed for live monitors.
    with (args.out / "progress.log").open("a", encoding="utf-8") as progress:
        code = "timeout" if timed_out else str(exit_code)
        progress.write(f"{side['name']}\t{op}\t{elapsed:.6f}\t{code}\n")
        progress.flush()
        os.fsync(progress.fileno())
    return record


def _latest_record(manifest, name, op):
    for record in reversed(manifest["executions"]):
        if record.get("name") == name and record.get("op") == op:
            return record
    return None


def _receipt_reusable(manifest, side, op, report, fixture_sha256):
    """Fail-closed resume: reuse only a receipt bound to the CURRENT artifacts.

    The latest (name, op) execution must have exited 0 with status ok (the
    status and exit code are checked independently, not just via the hash);
    the receipt must bind the current binary digest, the ordered
    selected-library digests and the current fixture digest; the canonical
    report must hash-match that receipt, name the same fixture line, parse
    to EXACTLY the case set that invocation recorded (no any-op coverage)
    and re-derive the SAME per-case convergence status that was recorded
    (a capped/timed-out row is not the same evidence as a precision stop).
    Any doubt re-runs the op; earlier attempts (including failed ones) stay
    in the manifest under their own per-attempt paths, never overwritten.
    """
    record = _latest_record(manifest, side["name"], op)
    if record is None or record.get("status") != "ok" or record.get("exit_code") != 0:
        return False
    if record.get("binary_sha256") != side.get("binary_sha256"):
        return False
    if record.get("libraries") != side.get("libraries"):
        return False
    if record.get("fixture_sha256") != fixture_sha256:
        return False
    if not report.is_file() or report.stat().st_size == 0:
        return False
    if not record.get("report_sha256") or record["report_sha256"] != sha256_file(report):
        return False
    if not record.get("fixture_line"):
        return False
    try:
        if report_fixture(report) != record["fixture_line"]:
            return False
        cases = [key_object(k) for k in parse_report(report)]
    except ValueError:
        return False
    # The checked/convergence status is re-derived from the canonical bytes
    # and must match what the attempt recorded: the same case set with
    # different timer evidence (a capped row vs a precision stop) is not
    # reusable. The guard is named and isolated.
    stored = record.get("convergence")
    if not isinstance(stored, dict) or "cases" not in stored:
        return False

    def convergence_sig(receipt):
        return sorted((json.dumps(c["key"], sort_keys=True), c["converged"],
                       c["n"], c["ci"], c["verdict"]) for c in receipt["cases"])

    try:
        current = convergence_receipt(report)
    except ValueError:
        return False
    if (stored.get("all_converged") != current["all_converged"]
            or convergence_sig(stored) != convergence_sig(current)):
        return False
    expected = _expected_execution_cases(manifest, side["name"], op)
    # A report's own prior rows cannot establish complete requested coverage.
    # Unplanned v1 runs may execute, but are deliberately never reused.
    if expected is None or record.get("cases") != expected:
        return False
    if not isinstance(expected, list) or not expected:
        return False
    norm = lambda c: json.dumps(c, sort_keys=True)
    return sorted(cases, key=norm) == sorted(expected, key=norm)


def run_sides(args):
    sides = resolve_sides(args.sides)
    sequence = [(sides[label], op) for label in ("a", "b") for op in args.op]
    if args.repeat_a:
        sequence += [(dict(sides["a"], name=sides["a"]["name"] + ".again"), op)
                     for op in args.op]
    paths = [report_path(args.out, side["name"], op) for side, op in sequence]
    configuration = run_configuration(args, sides, args.op, args.max_cases)
    manifest = prepare_manifest(args, configuration, paths)
    evidence = None
    if getattr(args, "emit_evidence", None):
        evidence = kbench_evidence.EvidenceRun(_evidence_bundle_dir(args.out, args),
                                               _run_evidence_plan(args, configuration))
    failed = False
    statuses = {}
    for (side, op), report in zip(sequence, paths):
        if args.resume and _receipt_reusable(manifest, side, op, report,
                                             sha256_file(args.fixture)):
            manifest["skipped"].append(dict(name=side["name"], op=op,
                                            report=str(report), reason="receipt validated"))
            save_manifest(args.out, manifest)
            statuses[(side["name"], op)] = "skipped"
            if evidence:
                evidence.add_cell(dict(name=side["name"], op=op, status="skipped"))
                evidence.add_raw(report, name=side["name"] + "." + report.name)
            continue
        record = execute_op(args, side, op, report, manifest, args.max_cases)
        statuses[(side["name"], op)] = record["status"]
        if evidence:
            _evidence_record_cell(evidence, record, report)
        if record["status"] != "ok":
            failed = True
            print(f"rad-kbench {record['status']} for {side['name']}/{op}; "
                  "consult run.json/logs", file=sys.stderr)
    if evidence:
        evidence.add_raw(args.out / "run.json", name="run.json")
        lines = [f"ops={len(sequence)} ok={evidence.completed_cells} "
                 f"failed={evidence.failed_cells} skipped={evidence.skipped_cells}"]
        for side, op in sequence:
            lines.append(f"- {side['name']}/{op}: {statuses[(side['name'], op)]}")
        evidence.complete("pass" if not failed and not evidence.skipped_cells else "nonpass", lines,
                          manifest_extra=dict(
                              fixture_sha256=configuration["fixture_sha256"],
                              device=args.device,
                              wall_total_s=round(sum(r["wall_time_s"]
                                                     for r in manifest["executions"]), 3)))
    print(args.out / "run.json")
    return 1 if failed else 0


def probe(args):
    sides = resolve_sides(args.sides)
    side = sides[args.side]
    configuration = run_configuration(args, {args.side: side}, [args.op], 1)
    report = report_path(args.out, side["name"], args.op)
    manifest = prepare_manifest(args, configuration, [report])
    evidence = None
    if getattr(args, "emit_evidence", None):
        evidence = kbench_evidence.EvidenceRun(_evidence_bundle_dir(args.out, args),
                                               _run_evidence_plan(args, configuration))
    record = execute_op(args, side, args.op, report, manifest, 1)
    if evidence:
        _evidence_record_cell(evidence, record, report)
    count = 0
    if record["status"] == "ok":
        report_fixture(report)
        parse_report(report)
        count = len(section(report.read_text(encoding="utf-8"), "Speed", SPEED))
    if evidence:
        evidence.add_raw(args.out / "run.json", name="run.json")
        evidence.complete("pass" if record["status"] == "ok" else "nonpass",
                          [f"probe {side['name']}/{args.op}: "
                           f"{record['wall_time_s']:.3f} s, {count} Speed rows, "
                           f"status={record['status']}"],
                          manifest_extra=dict(
                              fixture_sha256=configuration["fixture_sha256"],
                              device=args.device))
    print(f"{side['name']}/{args.op}: {record['wall_time_s']:.3f} s, "
          f"{count} Speed rows; status={record['status']}")
    return 0 if record["status"] == "ok" else 1


def load_reports(path):
    directory = path.is_dir()
    paths = sorted(path.glob("*.report.md")) if directory else [path]
    cases, provenances = {}, []
    for item in paths:
        provenances.append(report_fixture(item))
        parsed = parse_report(item)
        if directory:
            op = item.name.removesuffix(".report.md")
            validate_ops([op])
            if {key[0] for key in parsed} != {op}:
                raise ValueError("report op does not match filename: " + str(item))
        duplicate = cases.keys() & parsed.keys()
        if duplicate:
            raise ValueError("duplicate case across reports: " + str(sorted(duplicate)[0]))
        cases.update(parsed)
    return cases, provenances


def manifest_expected_ops(left, right):
    """Use the matching run manifest to expose ops missing from both sides."""
    if left.parent != right.parent:
        return set()
    path = left.parent / "run.json"
    if not path.is_file():
        return set()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    config = manifest.get("configuration", {})
    sides = config.get("sides", {})
    if not isinstance(sides, dict) or set(sides) != {"a", "b"}:
        return set()
    if {left.name, right.name} != {sides["a"]["name"], sides["b"]["name"]}:
        return set()
    ops = config.get("ops")
    validate_ops(ops)
    return set(ops)


# ---------------------------------------------------------------------------
# v2 sides manifest and logical cell mapping (H01/H02, GW harness ladder
# design section 3a). The v1 parse/run/compare above is unchanged; this
# section is additive and card-free. A side is a tagged union over three
# kinds; a build id is a locator resolved through the existing build
# receipt owner, not a distinct timing semantics. Arbitrary command strings
# and unknown keys are refused.
#

class SidesError(ValueError):
    """A sides-manifest defect with a stable machine-readable code."""

    def __init__(self, code, detail):
        super().__init__(code + ": " + detail)
        self.code = code


class CellsError(ValueError):
    """A cells.json mapping defect with a stable machine-readable code."""

    def __init__(self, code, detail):
        super().__init__(code + ": " + detail)
        self.code = code


_NAME = re.compile(r"[A-Za-z0-9_-]+\Z")
_REF = re.compile(r"[A-Za-z0-9_.-]+\Z")
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
V2_KINDS = ("rad-kbench-library", "build-id", "legacy-lane-harness")
# Environment the runner owns; a side may never override it (v1 policy, kept).
V2_ENV_RUNNER_OWNED = ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "RADIANCE_HOME")
# Backend-scoped environment ALLOWLIST (design 3a): a side may declare only
# radiance's own knob namespace (RAD_/RADTEST_/RADIANCE_ settings, e.g.
# RAD_MTP_FULL_HEAD, RADIANCE_PROFILE_EVERY -- multi-underscore names are the
# norm) plus the one GPU queue knob the worker writes before HIP initialises
# (GPU_MAX_HW_QUEUES, moe-remote/r3_moe_worker.cpp:120). LD_PRELOAD, PATH and
# every unrelated variable stay runner-controlled; a denylist is not an
# allowlist.
V2_ENV_ALLOW = re.compile(r"(RAD[A-Z0-9]*_[A-Z0-9_]*|GPU_MAX_HW_QUEUES)\Z")
# The build owner's receipt (tools/bigcherry/build/builds.py validate_reuse):
# planned build_plan_id vs effective build_id recomputed from
# effective_configure, binary hash, toolchain and runtime bundle.
RECEIPT_REQUIRED = ("source_slice_id", "build_plan_id", "effective_configure",
                    "build_id", "binary_hash")
V2_SIDE_KEYS = {
    "rad-kbench-library": {"kind", "name", "env", "home", "binary", "libraries",
                           "abi", "toolchain", "sdk", "compiler", "source_digest"},
    "build-id": {"kind", "name", "env", "build_id", "receipt", "plan",
                 "work_root", "abi", "toolchain", "sdk", "compiler", "source_digest", "libraries"},
    "legacy-lane-harness": {"kind", "name", "env", "binary", "source_digest",
                            "variant", "arch"},
}
V2_SIDE_REQUIRED = {
    "rad-kbench-library": ("home", "libraries", "abi", "sdk", "compiler", "toolchain", "source_digest"),
    "build-id": ("build_id", "receipt", "plan", "work_root", "abi",
                 "libraries", "toolchain", "sdk", "compiler", "source_digest"),
    "legacy-lane-harness": ("binary", "source_digest", "variant", "arch"),
}
_BUILD_PLAN_FIELDS = ("source_slice_id", "phase", "platform", "targets",
                      "cmake_options", "backend", "variant_set",
                      "catalog_architectures", "requested_targets", "input_hashes",
                      "resource_report_hashes", "toolchain_request", "environment")


def _v2_fail(cond, code, detail, exc=SidesError):
    if not cond:
        raise exc(code, detail)


def _v2_name(value, what, exc=SidesError):
    _v2_fail(isinstance(value, str) and _NAME.fullmatch(value), "unsafe-name", what, exc)
    return value


def _v2_ref(value, what, exc=SidesError):
    _v2_fail(isinstance(value, str) and _REF.fullmatch(value), "unsafe-name", what, exc)
    return value


def _v2_digest(value, what, exc=SidesError):
    _v2_fail(isinstance(value, str) and _DIGEST.fullmatch(value), "bad-digest", what, exc)
    return value


def _v2_text(value, what, exc=SidesError):
    _v2_fail(isinstance(value, str) and value, "mixed-type",
             what + " must be a nonempty string", exc)
    return value


def _v2_dir(value, what):
    _v2_fail(isinstance(value, str) and value, "mixed-type", what + " must be a path string")
    path = Path(value).resolve()
    _v2_fail(path.is_dir(), "path-missing", what + " " + str(value))
    return path


def _v2_file(value, what):
    _v2_fail(isinstance(value, str) and value, "mixed-type", what + " must be a path string")
    path = Path(value).resolve()
    _v2_fail(path.is_file(), "path-missing", what + " " + str(value))
    return path


def _v2_env(raw, name):
    if raw is None:
        return {}
    _v2_fail(isinstance(raw, dict), "mixed-type", name + " env must be an object")
    result = {}
    for key, value in raw.items():
        _v2_fail(isinstance(key, str) and _NAME.fullmatch(key), "unsafe-name",
                 name + " env key " + str(key))
        _v2_fail(key not in V2_ENV_RUNNER_OWNED, "env-mismatch",
                 name + " env " + key + " is runner-controlled")
        _v2_fail(V2_ENV_ALLOW.fullmatch(key), "env-allowlist",
                 name + " env " + key + " is outside the backend allowlist")
        _v2_fail(key not in result, "duplicate-key", name + " env " + key)
        _v2_fail(isinstance(value, str), "mixed-type",
                 name + " env " + key + " must be a string")
        result[key] = value
    return result


def _v2_libraries(home, raw, name):
    """Digest every selected library; the ordered list is the hierarchy."""
    _v2_fail(isinstance(raw, list) and raw, "mixed-type",
             name + " libraries must be a nonempty list")
    seen = set()
    pairs = []
    for entry in raw:
        _v2_fail(isinstance(entry, str) and _REF.fullmatch(entry), "unsafe-name",
                 name + " library " + str(entry))
        _v2_fail(entry not in seen, "duplicate-library", name + " library " + entry)
        seen.add(entry)
        path = home / "kernels" / (entry + ".so")
        _v2_fail(path.is_file(), "library-missing", name + " " + str(path))
        pairs.append((entry, sha256_file(path)))
    return pairs


def _v2_pair_list(raw, name, what):
    """JSON list of [key, value] string pairs for the owner's plan fields."""
    _v2_fail(isinstance(raw, list), "mixed-type", name + " plan " + what + " must be a list")
    out = []
    for entry in raw:
        _v2_fail(isinstance(entry, list) and len(entry) == 2
                 and all(isinstance(x, str) and x for x in entry),
                 "mixed-type", name + " plan " + what + " entries are [string, string]")
        out.append((entry[0], entry[1]))
    return out


def _v2_build_plan(raw, name):
    """The side's PLANNED build, through the owner's BuildPlan identity.

    The plan's build_plan_id is the planned locator; the receipt's build_id is
    the EFFECTIVE id, recomputed by the owner from effective_configure. A
    side cannot claim compatibility by handing in a synthetic receipt: the
    owner's validate_reuse checks both identities plus the binary hash.
    """
    _v2_fail(isinstance(raw, dict), "mixed-type", name + " plan must be an object")
    unknown = set(raw) - set(_BUILD_PLAN_FIELDS)
    _v2_fail(not unknown, "unknown-key", name + " plan keys " + ", ".join(sorted(unknown)))
    for field in ("source_slice_id", "phase", "platform", "targets"):
        _v2_fail(field in raw, "missing-field", name + " plan lacks " + field)
    targets = raw["targets"]
    _v2_fail(isinstance(targets, list) and targets
             and all(isinstance(t, str) and t for t in targets),
             "mixed-type", name + " plan targets must be a nonempty list of strings")
    return builds.BuildPlan(
        source_slice_id=_v2_name(raw["source_slice_id"], name + " plan source_slice_id"),
        phase=_v2_name(raw["phase"], name + " plan phase"),
        platform=_v2_name(raw["platform"], name + " plan platform"),
        targets=tuple(_v2_name(t, name + " plan target") for t in targets),
        cmake_options=_v2_pair_list(raw.get("cmake_options", []), name, "cmake_options"),
        backend=_v2_name(raw.get("backend", "hip"), name + " plan backend"),
        variant_set=raw.get("variant_set"),
        catalog_architectures=tuple(raw.get("catalog_architectures", ())),
        requested_targets=tuple(raw.get("requested_targets", ())),
        input_hashes=_v2_pair_list(raw.get("input_hashes", []), name, "input_hashes"),
        resource_report_hashes=tuple(raw.get("resource_report_hashes", ())),
        toolchain_request=_v2_pair_list(raw.get("toolchain_request", []), name,
                                        "toolchain_request"),
        environment=_v2_pair_list(raw.get("environment", []), name, "environment"))


def _v2_receipt(path, name):
    receipt_path = _v2_file(str(path), name + " receipt")
    try:
        data = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SidesError("malformed-receipt", str(exc)) from exc
    _v2_fail(isinstance(data, dict), "mixed-type", name + " receipt must be an object")
    for key in RECEIPT_REQUIRED:
        _v2_fail(key in data, "receipt-incomplete", name + " receipt lacks " + key)
    _v2_fail(isinstance(data["effective_configure"], dict) and data["effective_configure"],
             "mixed-type", name + " receipt effective_configure must be a nonempty object")
    for key in ("source_slice_id", "build_plan_id", "build_id", "binary_hash"):
        _v2_fail(isinstance(data[key], str) and data[key], "mixed-type",
                 name + " receipt " + key + " must be a string")
    return receipt_path, data


def resolve_side_v2(label, raw):
    _v2_fail(isinstance(raw, dict), "mixed-type", "side " + label + " must be an object")
    kind = raw.get("kind")
    _v2_fail(kind in V2_KINDS, "unknown-kind", "side " + label + " kind " + str(kind))
    unknown = set(raw) - V2_SIDE_KEYS[kind]
    _v2_fail(not unknown, "unknown-key",
             "side " + label + " keys " + ", ".join(sorted(unknown)))
    name = _v2_name(raw.get("name", label), "side " + label + " name")
    # Required keys are validated BEFORE indexing so a missing key is a named
    # SidesError, never a KeyError.
    missing = [k for k in V2_SIDE_REQUIRED[kind] if k not in raw]
    _v2_fail(not missing, "missing-field",
             "side " + label + " lacks " + ", ".join(missing))
    identity = dict(label=label, name=name, kind=kind, env=_v2_env(raw.get("env"), name),
                    libraries=[], abi=None, sdk=None, compiler=None,
                    toolchain=None, source_digest=None, build_id=None,
                    build_plan_id=None, source_slice_id=None, receipt_sha256=None,
                    variant=None, arch=None)
    if kind == "rad-kbench-library":
        home = _v2_dir(raw["home"], "side " + name + " home")
        binary = _v2_file(raw.get("binary", str(home / "bin" / "rad-kbench")),
                          "side " + name + " binary")
        # The binary belongs to this home/backend; an arbitrary path is a
        # different artifact and is refused, not resolved.
        _v2_fail(binary.is_relative_to(home), "path-mismatch",
                 "side " + name + " binary must be inside its home: " + str(binary))
        identity["libraries"] = [dict(name=n, sha256=d)
                                 for n, d in _v2_libraries(home, raw["libraries"], name)]
        # ABI and toolchain provenance are declared, not inferred: the native
        # kernel backend's ISA is what the cross-side comparison is about.
        identity.update(abi=_v2_ref(raw["abi"], "side " + name + " abi"),
                        sdk=_v2_ref(raw["sdk"], "side " + name + " sdk"),
                        compiler=_v2_ref(raw["compiler"], "side " + name + " compiler"),
                        toolchain=_v2_ref(raw["toolchain"], "side " + name + " toolchain"),
                        source_digest=_v2_digest(raw["source_digest"], "side " + name + " source_digest"))
    elif kind == "build-id":
        # A build id is a LOCATOR: the planned BuildPlan plus the owner's
        # receipt, validated through the build owner's own resolver
        # (validate_reuse) -- planned vs effective id, effective configure,
        # binary hash, toolchain and runtime bundle. No synthetic shape.
        build_id = _v2_name(raw["build_id"], "side " + name + " build_id")
        plan = _v2_build_plan(raw["plan"], name)
        work_root = _v2_dir(raw["work_root"], "side " + name + " work_root")
        home = work_root / "builds" / plan.source_slice_id / plan.build_plan_id
        _v2_fail(home.is_dir(), "path-missing",
                 "side " + name + " build home " + str(home))
        binary = home / "bin" / "rad-kbench"
        _v2_fail(binary.is_file(), "binary-missing",
                 "side " + name + " " + str(binary))
        receipt_path, receipt = _v2_receipt(raw["receipt"], name)
        _v2_fail(receipt["build_id"] == build_id, "build-id-mismatch",
                 "side " + name + " says " + build_id + ", receipt says "
                 + str(receipt["build_id"]))
        expected_toolchain = _v2_ref(raw["toolchain"], "side " + name + " toolchain")
        runtime_bundle_hash = None
        if "runtime_bundle_hash" in receipt:
            artifacts = builds.resolve_runtime_artifacts(binary)
            runtime_bundle_hash = builds.runtime_bundle_hash(
                {builds.runtime_artifact_key(binary, a): builds.binary_hash(a)
                 for a in artifacts})
        try:
            builds.validate_reuse(receipt, plan, binary=binary,
                                  expected_toolchain=expected_toolchain,
                                  runtime_bundle_hash=runtime_bundle_hash)
        except builds.BuildIdentityError as exc:
            raise SidesError("owner-rejected", "build owner refused the receipt: "
                             + str(exc)) from exc
        identity.update(build_id=build_id,
                        build_plan_id=plan.build_plan_id,
                        source_slice_id=plan.source_slice_id,
                        receipt_sha256=sha256_file(receipt_path),
                        abi=_v2_ref(raw["abi"], "side " + name + " abi"),
                        toolchain=expected_toolchain,
                        sdk=_v2_ref(raw["sdk"], "side " + name + " sdk"),
                        compiler=_v2_ref(raw["compiler"], "side " + name + " compiler"),
                        source_digest=_v2_digest(raw["source_digest"], "side " + name + " source_digest"),
                        libraries=[dict(name=n, sha256=d) for n, d in
                                   _v2_libraries(home, raw["libraries"], name)])
    else:
        # legacy-lane-harness: a lab binary with its linked source digest, one named
        # variant and one allowed ISA; no model, no runner. Its ISA declaration
        # is its ABI for the cross-side check.
        binary = _v2_file(raw["binary"], "side " + name + " binary")
        identity.update(source_digest=_v2_digest(raw["source_digest"], "source_digest"),
                        variant=_v2_name(raw["variant"], "variant"),
                        arch=_v2_ref(raw["arch"], "arch"),
                        abi=_v2_ref(raw["arch"], "side " + name + " arch"))
    identity["binary"] = str(binary)
    identity["binary_sha256"] = sha256_file(binary)
    hierarchy = "\n".join(n + " " + d for n, d in
                          ((x["name"], x["sha256"]) for x in identity["libraries"]))
    identity["library_hierarchy_sha256"] = hashlib.sha256(hierarchy.encode("utf-8")).hexdigest()
    canonical = json.dumps({k: v for k, v in identity.items() if k != "side_sha256"},
                           sort_keys=True, separators=(",", ":"))
    identity["side_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return identity


def resolve_sides_v2(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SidesError("malformed-json", str(exc)) from exc
    _v2_fail(isinstance(data, dict), "mixed-type", "sides file must be an object")
    _v2_fail(data.get("version") == 2, "wrong-version", "version must be 2 for a v2 manifest")
    unknown = set(data) - {"version", "sides"}
    _v2_fail(not unknown, "unknown-key", "top-level keys " + ", ".join(sorted(unknown)))
    sides = data.get("sides")
    _v2_fail(isinstance(sides, dict) and set(sides) == {"a", "b"}, "invalid-labels",
             "v2 sides must have exactly a and b")
    resolved = {label: resolve_side_v2(label, sides[label]) for label in ("a", "b")}
    _v2_fail(resolved["a"]["name"] != resolved["b"]["name"], "duplicate-label",
             "both sides are named " + resolved["a"]["name"])
    abis = [r["abi"] for r in resolved.values() if r["abi"] is not None]
    if len(abis) == 2 and abis[0] != abis[1]:
        raise SidesError("abi-mismatch",
                         "a declares " + abis[0] + ", b declares " + abis[1])
    return resolved


def cli_sides(args):
    try:
        data = json.loads(args.file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SidesError("malformed-json", str(exc)) from exc
    if isinstance(data, dict) and data.get("version") == 2:
        identity = resolve_sides_v2(args.file)
    else:
        v1 = resolve_sides(args.file)
        identity = {label: dict(name=v1[label]["name"], kind="v1",
                                binary=v1[label]["binary"],
                                binary_sha256=v1[label]["binary_sha256"],
                                kernels=v1[label]["kernels"], env=v1[label]["env"])
                    for label in ("a", "b")}
    print(json.dumps(identity, indent=2, sort_keys=True))
    return 0


# ---------------------------------------------------------------------------
# Logical cell mapping (H02): fixture cell / projection / semantics mapped to
# a concrete native row and a concrete legacy kernel by reviewed declaration.
# Never inferred from similar names.
#

CELL_SEMANTICS = ("op", "projection", "phase", "arch", "role", "tokens",
                  "top_k", "n_expert", "dtype", "a_order", "parts")
CELL_REQUIRED = set(CELL_SEMANTICS) | {"comparator", "sides", "operand_shape"}
CELL_ALLOWED = CELL_REQUIRED | {"boundary_dtype", "expected_refusals"}
# Per-side concrete declaration: the physical operand shape/strides and the
# activation contract are part of what the implementation row binds to (design
# 3a), not free text.
CELL_SIDE_KEYS = {"domain", "implementation", "declared_dtype",
                  "declared_a_order", "layout_transform",
                  "operand_shape", "strides", "activation_contract", "row"}
# Optional per-side `row`: the EXACT physical case key the provider's checked
# report emits for this cell (key_object form). It is a reviewed declaration,
# not an inference: the cross-provider join matches report rows to it by
# equality and refuses every row it does not name (no report-name
# normalisation of any kind).
CELL_ROW_FIELDS = ("op", "kernel_family", "geometry", "step_key", "step",
                   "operands")
PROJECTIONS = ("gate_up", "down")
PHASES = ("decode", "prefill")
ROLES = ("engine", "helper")
A_ORDERS = ("token", "sorted")
DOMAINS = ("native", "legacy")
COMPARATORS = ("same-format", "cross-format-chain")


def _cell_fail(cond, code, detail):
    if not cond:
        raise CellsError(code, detail)


def _cell_int(value, what):
    _cell_fail(isinstance(value, int) and not isinstance(value, bool) and value > 0,
               "invalid-value", what)
    return value


def _cell_row_text(value, what):
    """A report-table cell is free text bounded by pipes: allow nonempty
    strings without line breaks so the declaration can still match the exact
    parsed row, and nothing else is inferred from it."""
    _cell_fail(isinstance(value, str) and value and "\n" not in value
               and "\t" not in value, "unsafe-name", what)
    return value


def _cell_row(raw, where, label, op, implementation, declared_dtype):
    """Validate the side's EXACT physical row declaration (key_object form).

    Consistency against the side declaration is checked by equality: the row
    must name this cell's op, this side's implementation kernel and this
    side's declared dtype. The step fields must be exactly what the report
    parser (geometry + kbench_step.SIZE_KEYS) can produce, so a declaration
    the parser could never emit is refused, not silently unmatched.
    """
    _cell_fail(isinstance(raw, dict), "mixed-type", where + " side " + label + " row")
    unknown = set(raw) - set(CELL_ROW_FIELDS)
    _cell_fail(not unknown, "unknown-key",
               where + " side " + label + " row keys " + ", ".join(sorted(unknown)))
    missing = [k for k in CELL_ROW_FIELDS if k not in raw]
    _cell_fail(not missing, "missing-field",
               where + " side " + label + " row fields " + ", ".join(sorted(missing)))
    _cell_fail(_v2_ref(raw["op"], where + " side " + label + " row op", exc=CellsError) == op,
               "row-op-mismatch",
               where + " side " + label + " row op " + str(raw["op"]) + " != cell op " + op)
    _cell_fail(_v2_ref(raw["kernel_family"], where + " side " + label
                       + " row kernel_family", exc=CellsError) == implementation,
               "row-kernel-mismatch",
               where + " side " + label + " row kernel " + str(raw["kernel_family"])
               + " != declared implementation " + implementation)
    geom = raw["geometry"]
    _cell_fail(isinstance(geom, dict), "mixed-type", where + " side " + label
               + " row geometry must be an object")
    for key, value in geom.items():
        _cell_fail(isinstance(key, str) and _REF.fullmatch(key), "unsafe-name",
                   where + " side " + label + " row geometry key " + str(key))
        _cell_row_text(value, where + " side " + label + " row geometry " + key)
    dtype = geom.get("dtype")
    _cell_fail(dtype is not None and dtype == declared_dtype, "row-dtype-mismatch",
               where + " side " + label + " row geometry dtype " + str(dtype)
               + " != declared dtype " + declared_dtype)
    step_key = raw["step_key"]
    _cell_fail(step_key == "" or _REF.fullmatch(step_key), "unsafe-name",
               where + " side " + label + " row step_key " + str(step_key))
    step = raw["step"]
    _cell_fail(step is None or (isinstance(step, int) and not isinstance(step, bool)
                                and step >= 0), "invalid-value",
               where + " side " + label + " row step " + repr(step))
    _cell_fail((step_key == "") == (step is None), "invalid-value",
               where + " side " + label + " row step_key and step must both be "
               "present or both absent")
    _cell_fail(step_key in ("", *kbench_step.SIZE_KEYS), "invalid-value",
               where + " side " + label + " row step_key " + repr(step_key)
               + " is not a parser size key")
    _cell_fail(step_key not in geom, "invalid-value",
               where + " side " + label + " row step_key appears in geometry")
    _cell_fail(not (set(geom) & set(kbench_step.SIZE_KEYS) - {step_key}),
               "invalid-value",
               where + " side " + label + " row geometry carries a parser size "
               "key that is not its step_key")
    _cell_row_text(raw["operands"], where + " side " + label + " row operands")
    return dict(op=raw["op"], kernel_family=raw["kernel_family"],
                geometry=dict(geom), step_key=step_key, step=step,
                operands=raw["operands"])


def cell_id_of(semantic):
    """Stable logical id over the semantic fields, which include the comparator
    and the cross-format boundary dtype as well as the fixture geometry; side
    implementations never change it."""
    blob = json.dumps(semantic, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def load_cells(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CellsError("malformed-json", str(exc)) from exc
    _cell_fail(isinstance(data, dict), "mixed-type", "cells file must be an object")
    _cell_fail(data.get("version") == 1, "wrong-version", "version must be 1")
    unknown = set(data) - {"version", "cells"}
    _cell_fail(not unknown, "unknown-key", "top-level keys " + ", ".join(sorted(unknown)))
    raw_cells = data.get("cells")
    _cell_fail(isinstance(raw_cells, list) and raw_cells, "mixed-type",
               "cells must be a nonempty list")
    cells = []
    seen_ids = set()
    impl_map = {}
    row_map = {}
    for index, raw in enumerate(raw_cells):
        where = "cell " + str(index)
        _cell_fail(isinstance(raw, dict), "mixed-type", where)
        unknown = set(raw) - CELL_ALLOWED
        _cell_fail(not unknown, "unknown-key",
                   where + " keys " + ", ".join(sorted(unknown)))
        missing = [k for k in CELL_REQUIRED if k not in raw]
        _cell_fail(not missing, "missing-field",
                   where + " fields " + ", ".join(sorted(missing)))
        op = _v2_ref(raw["op"], where + " op", exc=CellsError)
        arch = _v2_ref(raw["arch"], where + " arch", exc=CellsError)
        dtype = _v2_ref(raw["dtype"], where + " dtype", exc=CellsError)
        operand_shape = _v2_ref(raw["operand_shape"], where + " operand_shape", exc=CellsError)
        _cell_fail(raw["role"] in ROLES, "invalid-value", where + " role " + str(raw["role"]))
        _cell_fail(raw["projection"] in PROJECTIONS, "invalid-value",
                   where + " projection " + str(raw["projection"]))
        _cell_fail(raw["phase"] in PHASES, "invalid-value", where + " phase " + str(raw["phase"]))
        _cell_fail(raw["a_order"] in A_ORDERS, "invalid-value",
                   where + " a_order " + str(raw["a_order"]))
        tokens = _cell_int(raw["tokens"], where + " tokens")
        top_k = _cell_int(raw["top_k"], where + " top_k")
        n_expert = _cell_int(raw["n_expert"], where + " n_expert")
        parts = _cell_int(raw["parts"], where + " parts")
        _cell_fail(top_k <= n_expert, "invalid-value", where + " top_k > n_expert")
        comparator = raw["comparator"]
        _cell_fail(comparator in COMPARATORS, "invalid-value",
                   where + " comparator " + str(comparator))
        if comparator == "cross-format-chain":
            boundary = raw.get("boundary_dtype")
            _cell_fail(isinstance(boundary, str) and _REF.fullmatch(boundary),
                       "missing-boundary",
                       where + " cross-format-chain needs a declared boundary_dtype")
        else:
            boundary = None
            _cell_fail(raw.get("boundary_dtype") is None, "unknown-key",
                       where + " boundary_dtype is only for cross-format-chain")
        sides = raw["sides"]
        _cell_fail(isinstance(sides, dict) and set(sides) == {"a", "b"},
                   "invalid-labels", where + " sides must have exactly a and b")
        side_out = {}
        for label in ("a", "b"):
            side = sides[label]
            _cell_fail(isinstance(side, dict), "mixed-type", where + " side " + label)
            unknown = set(side) - CELL_SIDE_KEYS
            _cell_fail(not unknown, "unknown-key",
                       where + " side " + label + " keys " + ", ".join(sorted(unknown)))
            missing = [k for k in ("domain", "implementation", "declared_dtype",
                                   "declared_a_order", "operand_shape", "strides",
                                   "activation_contract") if k not in side]
            _cell_fail(not missing, "missing-field",
                       where + " side " + label + " fields " + ", ".join(missing))
            _cell_fail(side["domain"] in DOMAINS, "invalid-value",
                       where + " side " + label + " domain " + str(side["domain"]))
            impl = _v2_ref(side["implementation"],
                           where + " side " + label + " implementation",
                           exc=CellsError)
            declared_dtype = _v2_ref(side["declared_dtype"],
                                     where + " side " + label + " declared_dtype",
                                     exc=CellsError)
            _cell_fail(side["declared_a_order"] in A_ORDERS, "invalid-value",
                       where + " side " + label + " declared_a_order "
                       + str(side["declared_a_order"]))
            transform = side.get("layout_transform")
            _cell_fail(transform is None or (isinstance(transform, str)
                       and _REF.fullmatch(transform)), "unsafe-name",
                       where + " side " + label + " layout_transform")
            physical = {}
            for field in ("operand_shape", "strides", "activation_contract"):
                value = side.get(field)
                if value is not None:
                    physical[field] = _v2_ref(value, where + " side " + label
                                              + " " + field, exc=CellsError)
            if comparator == "same-format":
                _cell_fail(physical.get("operand_shape") == operand_shape,
                           "incompatible-operands", where + " side " + label
                           + " physical shape differs from logical operand_shape")
                if declared_dtype != dtype:
                    raise CellsError("wrong-dtype", where + " side " + label
                                     + ": declared " + declared_dtype
                                     + " but the cell domain is " + dtype)
                if side["declared_a_order"] != raw["a_order"]:
                    raise CellsError("wrong-a-order", where + " side " + label
                                     + ": declared " + str(side["declared_a_order"])
                                     + " but the cell domain is " + str(raw["a_order"]))
            else:
                # cross-format-chain: a side may differ from the cell domain
                # (that is the point of the chain), but only with a NAMED
                # token/sorted or dtype transform binding it to the cell.
                if ((declared_dtype != dtype
                         or side["declared_a_order"] != raw["a_order"])
                        and transform is None):
                    raise CellsError("missing-transform",
                                     where + " side " + label + " declares "
                                     + declared_dtype + "/"
                                     + str(side["declared_a_order"])
                                     + " but the cell domain is " + dtype + "/"
                                     + str(raw["a_order"])
                                     + " and has no named layout_transform")
            row = side.get("row")
            if row is not None:
                row = _cell_row(row, where, label, op, impl, declared_dtype)
            side_out[label] = dict(domain=side["domain"], implementation=impl,
                                   declared_dtype=declared_dtype,
                                   declared_a_order=side["declared_a_order"],
                                   layout_transform=transform, **physical)
            if row is not None:
                side_out[label]["row"] = row
        for field in ("operand_shape", "strides", "activation_contract"):
            if (side_out["a"].get(field) is not None
                    and side_out["b"].get(field) is not None):
                _cell_fail(side_out["a"][field] == side_out["b"][field],
                           "incompatible-operands",
                           where + " sides disagree on " + field
                           + ": " + side_out["a"][field] + " vs "
                           + side_out["b"][field])
        refusals = raw.get("expected_refusals")
        if refusals is None:
            refusals = []
        else:
            _cell_fail(isinstance(refusals, list)
                       and all(isinstance(x, str) and _REF.fullmatch(x)
                               for x in refusals),
                       "unsafe-name",
                       where + " expected_refusals must be a list of safe refs")
        # Logical identity covers the comparator and the cross-format boundary
        # as well as the fixture geometry: changing a boundary changes the
        # logical case, not just the label.
        semantic = dict(op=op, projection=raw["projection"], phase=raw["phase"],
                        arch=arch, role=raw["role"], tokens=tokens, top_k=top_k,
                        n_expert=n_expert, dtype=dtype, a_order=raw["a_order"],
                        parts=parts, comparator=comparator, boundary_dtype=boundary,
                        operand_shape=operand_shape)
        cid = cell_id_of(semantic)
        _cell_fail(cid not in seen_ids, "duplicate-cell",
                   where + " duplicates semantic cell " + cid)
        seen_ids.add(cid)
        # Uniqueness is over the COMPLETE concrete case descriptor per
        # side/label: the same kernel legitimately serves different geometries
        # (different tokens/top_k/parts), but one concrete case (implementation
        # + full geometry) may not be pooled into two cells.
        for label in ("a", "b"):
            key = (label, side_out[label]["domain"], side_out[label]["implementation"],
                   op, arch, raw["role"], dtype, raw["a_order"],
                   tokens, top_k, n_expert, parts, operand_shape,
                   json.dumps(side_out[label], sort_keys=True))
            if key in impl_map:
                raise CellsError("duplicate-map",
                                 side_out[label]["implementation"] + " ("
                                 + side_out[label]["domain"] + ") is already mapped to cell "
                                 + impl_map[key] + " for the same concrete case "
                                 + "(op/arch/role/dtype/a_order/tokens/top_k/n_expert/parts)")
            impl_map[key] = cid
            if "row" in side_out[label]:
                row_key = (label, json.dumps(side_out[label]["row"], sort_keys=True))
                if row_key in row_map:
                    raise CellsError("duplicate-row",
                                     side_out[label]["implementation"] + " ("
                                     + side_out[label]["domain"] + ") row is already "
                                     "declared for cell " + row_map[row_key])
                row_map[row_key] = cid
        cells.append(dict(cell_id=cid, **semantic, expected_refusals=refusals,
                          sides=side_out))
    return cells


def coverage_errors(cells, reported):
    """Every planned cell must be reported and nothing else; both failures name the case."""
    errors = []
    expected = {c["cell_id"] for c in cells}
    by_id = {c["cell_id"]: c for c in cells}
    seen = set()
    for cid in reported:
        if cid in seen:
            continue
        seen.add(cid)
        if cid not in expected:
            errors.append(CellsError("unplanned-case", str(cid)))
    for cid in sorted(expected - seen):
        c = by_id[cid]
        errors.append(CellsError(
            "missing-case",
            cid + " (" + c["op"] + " " + c["projection"] + " " + c["phase"] + " "
            + c["arch"] + " " + c["role"] + " dtype=" + c["dtype"]
            + " a_order=" + c["a_order"] + " tokens=" + str(c["tokens"]) + ")"))
    return errors


# ---------------------------------------------------------------------------
# Cross-provider comparison (blocker 4 of the H13 pilot preparation): the
# aa/abba commands join the two providers' reports through the validated
# logical-cell mapping instead of through exact row keys. Every report row
# must be the exact physical row the mapping declares for its provider side
# (and vice versa); the providers' different row/dtype keys are preserved in
# the output, never normalised. Side artifacts are bound by their v2
# identity digests and the mapping file is bound by its own digest, so a
# frozen calibration can never be re-pointed at a different (e.g. wrong
# transform) mapping.
#

def logical_case(cell):
    """The logical case descriptor a cell registers for scope/calibration.

    It is the semantic identity plus the cell_id: the provider-side
    implementations, rows and transforms never change it, so it is the unit
    of inference for the cross-provider comparison."""
    out = {"cell_id": cell["cell_id"]}
    for field in CELL_SEMANTICS:
        out[field] = cell[field]
    out["comparator"] = cell["comparator"]
    out["boundary_dtype"] = cell["boundary_dtype"]
    out["operand_shape"] = cell["operand_shape"]
    return out


def side_binding(cell, label):
    """The validated per-side declaration that binds a logical cell to the
    provider's physical row: the exact row key plus the declared dtype,
    physical shape and named transform. This is not an execution receipt."""
    side = cell["sides"][label]
    return dict(domain=side["domain"], implementation=side["implementation"],
                declared_dtype=side["declared_dtype"],
                declared_a_order=side["declared_a_order"],
                layout_transform=side.get("layout_transform"),
                operand_shape=side.get("operand_shape"),
                strides=side.get("strides"),
                activation_contract=side.get("activation_contract"),
                row=side["row"])


def require_cell_rows(cells, where):
    for cell in cells:
        for label in ("a", "b"):
            _cell_fail("row" in cell["sides"][label], "missing-row-declaration",
                       where + " cell " + cell["cell_id"] + " side " + label
                       + " lacks the declared physical row")


def bind_cell_reports(receipts, cells, label):
    """Exact full-coverage join of one provider's block receipts to the
    mapping's declared rows for that side.

    Returns [(cell, binding, parsed row key)] in the reports' case order.
    Refusals are named: a declared row absent from the reports is a coverage
    gap (missing-row); a reported row no cell declares for this provider is
    unmatched data (unmatched-row) and is never averaged or renamed.
    """
    declared = {}
    for cell in cells:
        key = json.dumps(cell["sides"][label]["row"], sort_keys=True)
        _cell_fail(key not in declared, "duplicate-row",
                   "cell side " + label + " row " + key + " is declared twice")
        declared[key] = (cell, side_binding(cell, label))
    first = receipts[0]
    reported = {json.dumps(c["key"], sort_keys=True) for c in first["cases"]}
    for key in sorted(reported - set(declared)):
        raise CellsError("unmatched-row",
                         "provider " + label + " report "
                         + first["report_sha256"][:12] + " carries row " + key
                         + " that no validated cell declares for side " + label)
    for key in sorted(set(declared) - reported):
        cell, _ = declared[key]
        raise CellsError("missing-row",
                         "cell " + cell["cell_id"] + " side " + label + " row "
                         + key + " is absent from report "
                         + first["report_sha256"][:12]
                         + " (case coverage gap)")
    ordered = []
    for case in first["cases"]:
        cell, binding = declared[json.dumps(case["key"], sort_keys=True)]
        ordered.append((cell, binding, case["key"]))
    return ordered


def assert_distinct_provider_rows(cells, where):
    """The two providers must declare different physical rows: the same row
    key on both sides is a wrong-provider mapping, not a comparison."""
    a_rows = {json.dumps(c["sides"]["a"]["row"], sort_keys=True) for c in cells}
    b_rows = {json.dumps(c["sides"]["b"]["row"], sort_keys=True) for c in cells}
    overlap = a_rows & b_rows
    _cell_fail(not overlap, "cross-provider-row",
               where + " rows are declared for BOTH providers: "
               + ", ".join(sorted(overlap)))


def cli_cells(args):
    path = args.file
    cells = load_cells(path)
    if args.report_cases is not None:
        try:
            reported = json.loads(args.report_cases.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CellsError("malformed-json", str(exc)) from exc
        _cell_fail(isinstance(reported, list)
                   and all(isinstance(x, str) for x in reported),
                   "mixed-type", "report cases must be a list of cell ids")
        errors = coverage_errors(cells, reported)
        for err in errors:
            print("kbench_ab: " + str(err), file=sys.stderr)
        if errors:
            return 1
    for c in cells:
        print(f"{c['cell_id']}  {c['op']} {c['projection']} {c['phase']} {c['arch']} "
              f"{c['role']} dtype={c['dtype']} a_order={c['a_order']} tokens={c['tokens']} "
              f"top_k={c['top_k']} n_expert={c['n_expert']} parts={c['parts']} "
              f"{c['comparator']} a={c['sides']['a']['domain']}:"
              f"{c['sides']['a']['implementation']} b={c['sides']['b']['domain']}:"
              f"{c['sides']['b']['implementation']}")
    return 0


# ---------------------------------------------------------------------------
# H03: paired blocks, convergence receipt and the A/A-derived
# noninferiority bound. Pure, card-free, seeded; the unit of inference is the
# block (a fresh-process cycle), never the launch. No performance threshold
# is supplied: x_log is derived only from measured A/A blocks, and every
# statistical level (quantile, confidence, drift alpha, seed, iterations)
# must be pre-registered by the caller.
#

# Pinned timer policy (vendor radiance kbench_timer.cpp:30-35: kMinReps = 6,
# kCiPct = 1.0; kbench_core.cpp:462-468 timing_done): the batch stops at the
# caller's rep cap OR at n >= kMinReps with ci <= kCiPct. Only the precision
# stop proves convergence; a capped or sub-minimum row is inconclusive, so
# both named constants must be met to call a row converged.
K_MIN_REPS = 6
K_CI_PCT = 1.0


def _timing_converged(us, n, ci):
    """(converged, named reason) against the pinned timer policy above."""
    if us is None:
        return False, "no device time (correctness-only or failed case)"
    if n is None or ci is None:
        return False, "missing timer fields n/ci"
    if not math.isfinite(ci):
        return False, "non-finite ci"
    if n < K_MIN_REPS:
        return False, ("below pinned minimum reps: n=" + str(n) + " < "
                       + str(K_MIN_REPS))
    if ci < 0:
        return False, "negative timer interval"
    if ci > K_CI_PCT:
        return False, ("capped interval: ci=" + str(ci) + "% exceeds the pinned "
                       "precision stop kCiPct=" + str(K_CI_PCT) + "%")
    return True, ("precision stop: n>=" + str(K_MIN_REPS) + " and ci<="
                  + str(K_CI_PCT) + "% per the pinned timer policy")


def convergence_receipt(path):
    """Card-free per-case convergence receipt for one rad-kbench report.

    Built from the FULL parsed case set (parse_report), not just Speed rows:
    a correctness-only or failed case appears with a named unconverged reason
    instead of vanishing. A case is timing-converged only under the pinned
    timer policy (_timing_converged); the correctness verdict/margin is
    carried separately, so a finite CI never licenses a comparison of a
    failed or timing-only row. Raw timer fields are kept so later artifacts
    bind to this exact report.
    """
    path = Path(path)
    # H13a schema1 is row-only launch/oracle JSON, not a native report.
    # Its batch list has no precision-stop n/ci or conversion-chain timer.
    # Do not manufacture those fields or a provider identity from it.
    if path.read_text(encoding="utf-8").lstrip().startswith("{"):
        raise ValueError("unsupported-measurement-format: H13a launch/oracle JSON "
                         "cannot supply native checked report convergence or "
                         "measured conversion-chain identity")
    fixture_line = report_fixture(path)
    parsed = parse_report(path)
    timing = {}
    for row in section(path.read_text(encoding="utf-8"), "Speed", SPEED):
        timing[casekey(row)] = dict(n=number(row["n"], "n"), ci=number(row["ci"], "ci"),
                                    min=number(row["min"], "min"),
                                    p90=number(row["p90"], "p90"))
    cases = []
    for key in sorted(parsed, key=lambda k: json.dumps(key_object(k), sort_keys=True)):
        record = parsed[key]
        t = timing.get(key)
        raw_n = t["n"] if t else None
        if raw_n is not None and (raw_n <= 0 or raw_n != int(raw_n)):
            raise ValueError("timer n must be a positive integer")
        n = int(raw_n) if raw_n is not None else None
        converged, reason = _timing_converged(record["us"], n,
                                              t["ci"] if t else None)
        cases.append(dict(key=key_object(key), n=n,
                          ci=t["ci"] if t else None,
                          min=t["min"] if t else None,
                          p90=t["p90"] if t else None,
                          us=record["us"], verdict=record["verdict"],
                          rel_l2=record["rel_l2"], tolerance=record["tolerance"],
                          margin=margin(record), converged=converged,
                          reason=reason))
    return dict(fixture=fixture_line, report_sha256=sha256_file(path),
                cases=cases, all_converged=all(c["converged"] for c in cases))


def _save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def _parsed_block_reports(reports):
    """Parse block reports; require one well-formed fixture, identical case
    coverage in every report and full convergence in every case."""
    if not reports:
        raise ValueError("at least one report is required")
    parsed = []
    fixture_line = None
    for path in reports:
        receipt = convergence_receipt(path)
        if fixture_line is None:
            fixture_line = receipt["fixture"]
        elif receipt["fixture"] != fixture_line:
            raise ValueError("reports name different fixtures")
        parsed.append(receipt)
    keys = [c["key"] for c in parsed[0]["cases"]]
    for receipt in parsed[1:]:
        if [c["key"] for c in receipt["cases"]] != keys:
            raise ValueError("reports do not cover the same cases")
    for receipt in parsed:
        for c in receipt["cases"]:
            if not c["converged"]:
                raise ValueError("unconverged case "
                                 + json.dumps(c["key"], sort_keys=True)
                                 + " in report " + receipt["report_sha256"][:12]
                                 + ": " + c["reason"])
    return parsed, fixture_line, keys


def _case_us(receipts, key):
    values = []
    for receipt in receipts:
        for c in receipt["cases"]:
            if c["key"] == key:
                values.append(c["us"])
                break
    return values


def cli_receipt(args):
    _save_json(args.out, convergence_receipt(args.report))
    return 0


def _v2_device(value, what):
    _v2_fail(isinstance(value, str) and re.fullmatch(r"[0-9]+(,[0-9]+)*\Z", value),
             "unsafe-name", what + " must be a comma list of card indices")
    return value


def _bonferroni_per_cell(confidence, cells):
    """Registered familywise policy: conservative multiplicity correction.

    m required cells are decided at overall level 1 - confidence, so each
    cell's coverage is 1 - (1 - confidence)/m (Bonferroni). The policy is
    frozen into the calibration and consumed by the A/B step, never chosen
    per cell after seeing the data.
    """
    return 1.0 - (1.0 - confidence) / cells


def cli_aa(args):
    if args.order != "AA":
        raise ValueError("aa calibration requires --order AA")
    cells = load_cells(args.cells) if args.cells else None
    receipts, fixture_line, keys = _parsed_block_reports(args.a_report)
    per_block = args.order.count("A")
    if not receipts or len(receipts) % per_block:
        raise ValueError("--a-report must appear a whole number of times per A in the order")
    side = _v2_digest(args.side, "side")
    device = _v2_device(args.device, "device")
    extra = dict(mode="exact-keys")
    if cells is not None:
        # Cross-provider mode: the case unit is the validated logical cell;
        # its A-side physical row is the one the mapping declares for the
        # provider under calibration. The mapping file and the per-side
        # binding (row/dtype/transform) are frozen into the receipt.
        require_cell_rows(cells, "aa")
        ordered = bind_cell_reports(receipts, cells, "a")
        keys = sorted((logical_case(c) for c in cells),
                      key=lambda c: json.dumps(c, sort_keys=True))
        row_by_cell = {cell["cell_id"]: parsed for cell, _, parsed in ordered}
        binding_by_cell = {c["cell_id"]: side_binding(c, "a") for c in cells}
        scope = _calibration_scope(args.scope, cell_mode=True)
        if scope["required_cases"] != keys:
            raise ValueError("scope required_cases differ from the validated cell mapping")
        extra = dict(mode="cells", measurement_admission="unverified",
                     cells_sha256=sha256_file(args.cells),
                     cell_bindings={json.dumps(l, sort_keys=True):
                                    dict(cell_id=l["cell_id"], side="a",
                                         binding=binding_by_cell[l["cell_id"]])
                                    for l in keys})
        times_for = lambda logical: _case_us(receipts, row_by_cell[logical["cell_id"]])
    else:
        scope = _calibration_scope(args.scope)
        if scope["required_cases"] != keys:
            raise ValueError("reports differ from registered required cases")
        times_for = lambda key: _case_us(receipts, key)
    count = len(keys)
    per_cell = _bonferroni_per_cell(args.confidence, count)
    cases = {}
    for key in keys:
        key_str = json.dumps(key, sort_keys=True)
        cases[key_str] = aa_calibration(args.order, times_for(key),
                                        args.quantile, per_cell,
                                        args.drift_alpha, args.seed, args.iterations,
                                        args.max_x_log)
    _save_json(args.out, dict(version=2, fixture=fixture_line, side=side,
                              device=device, scope=scope, order=args.order,
                              quantile=args.quantile, confidence=args.confidence,
                              familywise=dict(method="bonferroni", cells=count,
                                              per_cell_confidence=per_cell),
                              drift_alpha=args.drift_alpha, seed=args.seed,
                              iterations=args.iterations, max_x_log=args.max_x_log,
                              reports=[r["report_sha256"] for r in receipts],
                              cases=cases, **extra))
    for key_str, receipt in sorted(cases.items()):
        bound = "-" if receipt["x_log"] is None else f"{receipt['x_log']:.6f}"
        print(f"{key_str}  status={receipt['status']} x_log={bound} n={receipt['n']}")
    return 0


AA_STATUSES = ("ok", "drift", "underpowered", "resolution-unbounded")


def _v2_logical_case(value, what):
    """A registered logical cell descriptor: the validated mapping's semantic
    identity plus its recomputed cell_id. The id must recompute from the
    descriptor's own fields, so a hand-written scope cannot register a cell
    the mapping could never produce."""
    _v2_fail(isinstance(value, dict), "mixed-type", what + " must be an object")
    fields = {"cell_id", *CELL_SEMANTICS, "comparator", "boundary_dtype",
              "operand_shape"}
    unknown = set(value) - fields
    _v2_fail(not unknown, "unknown-key",
             what + " keys " + ", ".join(sorted(unknown)))
    missing = [k for k in fields if k not in value]
    _v2_fail(not missing, "missing-field",
             what + " fields " + ", ".join(sorted(missing)))
    for field in ("op", "projection", "phase", "arch", "role", "dtype", "a_order",
                  "comparator", "operand_shape"):
        _v2_ref(value[field], what + " " + field)
    _v2_fail(value["projection"] in PROJECTIONS, "invalid-value", what + " projection")
    _v2_fail(value["phase"] in PHASES, "invalid-value", what + " phase")
    _v2_fail(value["role"] in ROLES, "invalid-value", what + " role")
    _v2_fail(value["a_order"] in A_ORDERS, "invalid-value", what + " a_order")
    _v2_fail(value["comparator"] in COMPARATORS, "invalid-value", what + " comparator")
    boundary = value["boundary_dtype"]
    _v2_fail(boundary is None or (isinstance(boundary, str)
                                  and _REF.fullmatch(boundary)),
             "invalid-value", what + " boundary_dtype")
    _v2_fail((boundary is not None)
             == (value["comparator"] == "cross-format-chain"),
             "invalid-value", what + " boundary_dtype is only for cross-format-chain")
    for field in ("tokens", "top_k", "n_expert", "parts"):
        _v2_fail(isinstance(value[field], int) and not isinstance(value[field], bool)
                 and value[field] > 0, "invalid-value", what + " " + field)
    _v2_fail(value["top_k"] <= value["n_expert"], "invalid-value",
             what + " top_k > n_expert")
    semantic = {k: value[k] for k in CELL_SEMANTICS}
    semantic["comparator"] = value["comparator"]
    semantic["boundary_dtype"] = boundary
    semantic["operand_shape"] = value["operand_shape"]
    _v2_fail(cell_id_of(semantic) == value["cell_id"], "bad-digest",
             what + " cell_id does not recompute from its own fields")
    return value


def _calibration_scope(path, cell_mode=False):
    """Caller-registered measurement regime, never inferred from report text.

    These declarations bind compatibility; collecting hardware/thermal evidence
    remains the measurement owner's responsibility. In cross-provider
    (cell) mode `required_cases` is the registered list of LOGICAL cell
    descriptors, not physical row keys: the providers' rows differ by design.
    """
    scope = json.loads(Path(path).read_text(encoding="utf-8"))
    fields = {"fixture_sha256", "cache_policy", "thermal_policy", "power_policy",
              "device_bdf", "required_cases"}
    if not isinstance(scope, dict) or set(scope) != fields:
        raise ValueError("calibration scope requires exactly " + ", ".join(sorted(fields)))
    _v2_digest(scope["fixture_sha256"], "scope fixture_sha256")
    for field in fields - {"fixture_sha256", "device_bdf", "required_cases"}:
        _v2_ref(scope[field], "scope " + field)
    bdf = scope["device_bdf"]
    if not isinstance(bdf, str) or not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", bdf):
        raise ValueError("scope device_bdf must be a canonical PCI BDF")
    cases = scope["required_cases"]
    if not (isinstance(cases, list) and cases):
        raise ValueError("scope required_cases must be a nonempty list")
    if cell_mode:
        for index, case in enumerate(cases):
            _v2_logical_case(case, "scope required_cases " + str(index))
    else:
        key_fields = {"op", "kernel_family", "geometry", "step_key", "step",
                      "operands"}
        if any(not isinstance(c, dict) or set(c) != key_fields for c in cases):
            raise ValueError("scope required_cases must be nonempty complete case keys")
    canonical = [json.dumps(c, sort_keys=True) for c in cases]
    if len(set(canonical)) != len(canonical):
        raise ValueError("scope required_cases contains duplicate case keys")
    return dict(scope, required_cases=sorted(cases, key=lambda c: json.dumps(c, sort_keys=True)))


def _load_calibration(path, fixture_line, keys, side, device, scope,
                      cells=None, cells_path=None):
    """Validate the ENTIRE calibration schema and its matching scope.

    Version 1 receipts carried the inverted confidence convention and no
    scope binding; they are refused, not migrated. Scope identity is the
    registered artifact (side digest), the device, the fixture line, the
    case set, the policy levels, the familywise adjustment and every
    per-case status/field -- an AA receipt can never be reused across
    unrelated artifacts that merely print the same fixture line.

    In cross-provider mode the calibration must additionally re-verify to
    the SAME validated mapping: the mapping file digest (cells_sha256) and
    the frozen per-cell A-side binding (physical row, dtype, transform)
    must both match. A transform or row edit after the AA freeze changes
    at least one of them and is refused by name.
    """
    try:
        calib = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("calibration unreadable: " + str(exc)) from exc
    if not isinstance(calib, dict):
        raise ValueError("calibration must be an object")
    if calib.get("version") != 2:
        raise ValueError("calibration must be version 2 (v1 receipts are not "
                         "migrated: inverted confidence convention, no scope)")
    mode = calib.get("mode", "exact-keys")
    if cells is None:
        if mode != "exact-keys":
            raise ValueError("calibration-mode-mismatch: the frozen calibration is "
                             "a cross-provider (cells) receipt and cannot be "
                             "consumed by the exact-key join")
    else:
        if mode != "cells":
            raise ValueError("calibration-mode-mismatch: cross-provider abba "
                             "requires a calibration frozen from the validated "
                             "cell mapping")
        if calib.get("cells_sha256") != sha256_file(cells_path):
            raise ValueError("calibration-mapping-differs: the frozen calibration "
                             "was registered against a different cells.json "
                             "(cells_sha256); a re-pointed mapping is refused, "
                             "not re-frozen")
        expected_bindings = {json.dumps(logical_case(c), sort_keys=True):
                             dict(cell_id=c["cell_id"], side="a",
                                  binding=side_binding(c, "a"))
                             for c in cells}
        if calib.get("cell_bindings") != expected_bindings:
            raise ValueError("calibration-binding-differs: the frozen per-cell "
                             "side binding (row/dtype/transform) no longer "
                             "matches the validated mapping")
    for field in ("fixture", "side", "device", "order", "quantile", "confidence",
                  "familywise", "drift_alpha", "seed", "iterations", "max_x_log",
                  "reports", "cases", "scope"):
        if field not in calib:
            raise ValueError("calibration lacks " + field)
    _check_levels(calib["quantile"], calib["confidence"], calib["drift_alpha"],
                  calib["seed"], calib["iterations"])
    if not (isinstance(calib["max_x_log"], (int, float))
            and not isinstance(calib["max_x_log"], bool)
            and math.isfinite(calib["max_x_log"]) and calib["max_x_log"] > 0):
        raise ValueError("calibration max_x_log must be a finite positive number")
    if calib["order"] != "AA":
        raise ValueError("calibration must be A/A")
    if _v2_digest(calib["side"], "calibration side") != side:
        raise ValueError("calibration was registered for a different artifact "
                         "(side digest)")
    if _v2_device(calib["device"], "calibration device") != device:
        raise ValueError("calibration was registered for a different device")
    if not isinstance(calib["fixture"], str) or calib["fixture"] != fixture_line:
        raise ValueError("calibration fixture differs from the A/B reports")
    if scope["required_cases"] != keys:
        raise ValueError("scope required_cases differ from the validated cell mapping"
                         if cells is not None
                         else "reports differ from registered required cases")
    if calib["scope"] != scope:
        raise ValueError("calibration scope differs (fixture/cache/thermal/power/BDF)")
    fw = calib["familywise"]
    if not isinstance(fw, dict) or fw.get("method") != "bonferroni":
        raise ValueError("calibration familywise must be the registered bonferroni policy")
    cells = fw.get("cells")
    if not isinstance(cells, int) or isinstance(cells, bool) or cells < 1:
        raise ValueError("calibration familywise cells must be a positive integer")
    if cells != len(keys):
        raise ValueError("calibration familywise cell count differs from required cases")
    per_cell = fw.get("per_cell_confidence")
    if not (isinstance(per_cell, (int, float)) and not isinstance(per_cell, bool)
            and 0 < per_cell < 1):
        raise ValueError("calibration per_cell_confidence must be in (0,1)")
    if abs(per_cell - _bonferroni_per_cell(calib["confidence"], cells)) > 1e-12:
        raise ValueError("calibration familywise policy does not recompute")
    reports = calib["reports"]
    if not (isinstance(reports, list) and reports
            and all(isinstance(x, str) and _DIGEST.fullmatch(x) for x in reports)):
        raise ValueError("calibration reports must be a nonempty list of sha256 digests")
    cases = calib["cases"]
    if not isinstance(cases, dict):
        raise ValueError("calibration cases must be an object")
    if sorted(cases) != sorted(json.dumps(k, sort_keys=True) for k in keys):
        raise ValueError("calibration cases differ from the A/B cases")
    for key_str, case in sorted(cases.items()):
        if not isinstance(case, dict):
            raise ValueError("calibration case " + key_str + " must be an object")
        status = case.get("status")
        if status not in AA_STATUSES:
            raise ValueError("calibration case " + key_str + " status " + repr(status))
        n = case.get("n")
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise ValueError("calibration case " + key_str + " n must be a positive integer")
        if case.get("quantile") != calib["quantile"]:
            raise ValueError("calibration case " + key_str + " quantile mismatch")
        if case.get("confidence") != per_cell:
            raise ValueError("calibration case " + key_str
                             + " per-cell confidence mismatch")
        if (case.get("drift_alpha") != calib["drift_alpha"]
                or case.get("seed") != calib["seed"]
                or case.get("iterations") != calib["iterations"]
                or case.get("max_x_log") != calib["max_x_log"]):
            raise ValueError("calibration case " + key_str + " policy mismatch")
        if case.get("method") != "exact binomial order-statistic bound over AA blocks":
            raise ValueError("calibration case " + key_str + " lacks a named method")
        if case.get("order") != "AA" or n * 2 != len(reports):
            raise ValueError("calibration case block count/order differs from AA reports")
        x_log = case.get("x_log")
        if status == "ok":
            if not (isinstance(x_log, (int, float)) and not isinstance(x_log, bool)
                    and math.isfinite(x_log) and 0 <= x_log <= calib["max_x_log"]):
                raise ValueError("calibration case " + key_str
                                 + " ok x_log must be finite in [0, max_x_log]")
            rank = case.get("x_log_rank")
            if not isinstance(rank, int) or isinstance(rank, bool) or not 1 <= rank <= n:
                raise ValueError("calibration case " + key_str
                                 + " ok x_log_rank must be in 1..n")
            coverage = case.get("coverage_achieved")
            if not (isinstance(coverage, (int, float))
                    and not isinstance(coverage, bool) and 0 < coverage <= 1):
                raise ValueError("calibration case " + key_str
                                 + " ok coverage_achieved must be in (0,1]")
            expected_rank, expected_coverage = _aa_bound_rank(n, calib["quantile"], per_cell)
            if (rank != expected_rank or coverage < per_cell
                    or abs(coverage - expected_coverage) > 1e-12):
                raise ValueError("calibration rank/coverage does not recompute")
            p_value = case.get("trend_pvalue")
            if not (isinstance(p_value, (int, float))
                    and not isinstance(p_value, bool) and 0 < p_value <= 1):
                raise ValueError("calibration case " + key_str
                                 + " ok trend_pvalue must be in (0,1]")
        else:
            if x_log is not None:
                raise ValueError("calibration case " + key_str
                                 + " status " + status + " must carry x_log=null")
            if not isinstance(case.get("reason"), str) or not case["reason"]:
                raise ValueError("calibration case " + key_str
                                 + " non-ok status needs a named reason")
    return calib


def _side_verdicts(receipts, key):
    """The case's correctness verdict in every report of one side, in order.

    `key` is already a parsed key object (dict) from the block receipts."""
    target = key
    out = []
    for receipt in receipts:
        for c in receipt["cases"]:
            if c["key"] == target:
                out.append(c["verdict"])
                break
    return out


def _abba_per_case(args, calib, keys, times_for, verdicts_for, extra_key):
    """Shared per-case decision for both join modes: the comparative
    eligibility gate on exact checked receipts, then the paired-block
    verdict against the frozen A/A bound."""
    confidence = calib["familywise"]["per_cell_confidence"]
    seed = calib["seed"]
    iterations = calib["iterations"]
    results = []
    for key in keys:
        key_str = json.dumps(key, sort_keys=True)
        times = times_for(key)
        aa_receipt = calib["cases"][key_str]
        # Comparative eligibility is gated on an exact checked receipt: the
        # case's correctness verdict must be 'ok' in EVERY report of BOTH
        # sides. Timing-only, vacuous or failed rows are unverified, never
        # averaged into a decision.
        a_verdicts, b_verdicts = verdicts_for(key)
        if (len(set(a_verdicts)) != 1 or len(set(b_verdicts)) != 1
                or a_verdicts[0] != "ok" or b_verdicts[0] != "ok"):
            verdict = dict(status="unverified", x_log=aa_receipt.get("x_log"),
                           reason="comparison requires an exact checked (ok) "
                                  "correctness receipt on every report of both "
                                  "sides; got a=" + json.dumps(sorted(set(a_verdicts)))
                                  + ", b=" + json.dumps(sorted(set(b_verdicts))))
        elif "cell_id" in key:
            # A mapped row and caller-supplied artifact digest are declarations.
            # Neither native Markdown nor H13a JSON proves the common fixture,
            # executed provider, conversions, or checked/timed operand identity.
            verdict = dict(status="unverified", x_log=aa_receipt.get("x_log"),
                           reason="missing-measurement-identity: logical-cell "
                                  "comparison needs checked per-side artifact, "
                                  "fixture, conversion and full-chain timing "
                                  "receipts; mapping declarations are insufficient")
        else:
            verdict = paired_verdict(aa_receipt, args.order, times,
                                     confidence, seed, iterations)
        record = dict(key=key,
                      aa=dict(status=aa_receipt["status"],
                              x_log=aa_receipt.get("x_log"),
                              n=aa_receipt.get("n"),
                              x_log_rank=aa_receipt.get("x_log_rank"),
                              coverage_achieved=aa_receipt.get("coverage_achieved")),
                      a_verdicts=a_verdicts, b_verdicts=b_verdicts,
                      verdict=verdict)
        record.update(extra_key(key))
        results.append(record)
    return results


def _cli_abba_cells(args, cells, side, device):
    """Cross-provider paired-block comparison through the validated mapping."""
    b_side = _v2_digest(args.b_side, "b-side")
    if side == b_side:
        raise SidesError("identical-artifacts",
                         "cross-provider comparison requires two different "
                         "provider artifacts; --side and --b-side are the same digest")
    require_cell_rows(cells, "abba")
    assert_distinct_provider_rows(cells, "abba")
    a_receipts, fixture_line, _ = _parsed_block_reports(args.a_report)
    b_receipts, b_fixture, _ = _parsed_block_reports(args.b_report)
    # Bind before the cross-side fixture comparison: a row-count asymmetry
    # changes the recorded fixture line's case count, and the precise
    # coverage name (missing/unmatched row) is the actionable diagnosis. A
    # genuine provenance difference (same rows, different fixture) still
    # refuses right here.
    ordered_a = bind_cell_reports(a_receipts, cells, "a")
    ordered_b = bind_cell_reports(b_receipts, cells, "b")
    if b_fixture != fixture_line:
        raise ValueError("A and B reports must share the same recorded fixture")
    keys = sorted((logical_case(c) for c in cells),
                  key=lambda c: json.dumps(c, sort_keys=True))
    row_a = {cell["cell_id"]: parsed for cell, _, parsed in ordered_a}
    row_b = {cell["cell_id"]: parsed for cell, _, parsed in ordered_b}
    binding_a = {c["cell_id"]: side_binding(c, "a") for c in cells}
    binding_b = {c["cell_id"]: side_binding(c, "b") for c in cells}
    per_block_a, per_block_b = args.order.count("A"), args.order.count("B")
    if not a_receipts or len(a_receipts) % per_block_a:
        raise ValueError("--a-report must appear a whole number of times per A "
                         "of the order")
    if not b_receipts or len(b_receipts) % per_block_b:
        raise ValueError("--b-report must appear a whole number of times per B "
                         "of the order")
    blocks_a, blocks_b = len(a_receipts) // per_block_a, len(b_receipts) // per_block_b
    if blocks_a != blocks_b:
        raise ValueError("A and B block counts differ: " + str(blocks_a)
                         + " A blocks vs " + str(blocks_b) + " B blocks")
    scope = _calibration_scope(args.scope, cell_mode=True)
    calib = _load_calibration(args.calibration, fixture_line, keys, side, device,
                              scope, cells=cells, cells_path=args.cells)

    def times_for(key):
        a_us = _case_us(a_receipts, row_a[key["cell_id"]])
        b_us = _case_us(b_receipts, row_b[key["cell_id"]])
        times = []
        for block in range(blocks_a):
            a_index = b_index = 0
            for letter in args.order:
                if letter == "A":
                    times.append(a_us[block * per_block_a + a_index])
                    a_index += 1
                else:
                    times.append(b_us[block * per_block_b + b_index])
                    b_index += 1
        return times

    def verdicts_for(key):
        return (_side_verdicts(a_receipts, row_a[key["cell_id"]]),
                _side_verdicts(b_receipts, row_b[key["cell_id"]]))

    results = _abba_per_case(args, calib, keys, times_for, verdicts_for,
                             lambda key: dict(a_binding=binding_a[key["cell_id"]],
                                              b_binding=binding_b[key["cell_id"]]))
    overall = ("decided" if all(r["verdict"]["status"] in
                                ("regression", "improvement", "noninferior")
                                for r in results) else "inconclusive")
    _save_json(args.out, dict(version=2, mode="cells", measurement_admission="unverified",
                              order=args.order,
                              fixture=fixture_line,
                              calibration_sha256=sha256_file(args.calibration),
                              side=side, b_side=b_side, device=device,
                              reports_a=[r["report_sha256"] for r in a_receipts],
                              reports_b=[r["report_sha256"] for r in b_receipts],
                              cells_sha256=calib["cells_sha256"],
                              familywise=calib["familywise"],
                              registered_confidence=calib["confidence"],
                              confidence=calib["familywise"]["per_cell_confidence"],
                              seed=calib["seed"], iterations=calib["iterations"],
                              cases=results, overall=overall))
    for r in results:
        print(f"{json.dumps(r['key'], sort_keys=True)}  "
              f"verdict={r['verdict']['status']} aa={r['aa']['status']}")
    print("overall: " + overall)
    return 0


def cli_abba(args):
    if args.order not in ("AB", "BA", "ABBA", "BAAB"):
        raise ValueError("--order for abba must be AB, BA, ABBA or BAAB")
    if bool(getattr(args, "cells", None)) != bool(getattr(args, "b_side", None)):
        raise ValueError("--cells and --b-side must be passed together "
                         "(cross-provider mode)")
    side = _v2_digest(args.side, "side")
    device = _v2_device(args.device, "device")
    cells = load_cells(args.cells) if args.cells else None
    if cells is not None:
        return _cli_abba_cells(args, cells, side, device)
    a_receipts, fixture_line, keys = _parsed_block_reports(args.a_report)
    b_receipts, b_fixture, b_keys = _parsed_block_reports(args.b_report)
    if b_fixture != fixture_line or b_keys != keys:
        raise ValueError("A and B reports must share fixture and cases")
    per_block_a, per_block_b = args.order.count("A"), args.order.count("B")
    if not a_receipts or len(a_receipts) % per_block_a:
        raise ValueError("--a-report must appear a whole number of times per A "
                         "of the order")
    if not b_receipts or len(b_receipts) % per_block_b:
        raise ValueError("--b-report must appear a whole number of times per B "
                         "of the order")
    blocks_a, blocks_b = len(a_receipts) // per_block_a, len(b_receipts) // per_block_b
    if blocks_a != blocks_b:
        raise ValueError("A and B block counts differ: " + str(blocks_a)
                         + " A blocks vs " + str(blocks_b) + " B blocks")
    calib = _load_calibration(args.calibration, fixture_line, keys, side, device,
                              _calibration_scope(args.scope))

    def times_for(key):
        a_us = _case_us(a_receipts, key)
        b_us = _case_us(b_receipts, key)
        times = []
        for block in range(blocks_a):
            a_index = b_index = 0
            for letter in args.order:
                if letter == "A":
                    times.append(a_us[block * per_block_a + a_index])
                    a_index += 1
                else:
                    times.append(b_us[block * per_block_b + b_index])
                    b_index += 1
        return times

    results = _abba_per_case(args, calib, keys, times_for,
                             lambda key: (_side_verdicts(a_receipts, key),
                                          _side_verdicts(b_receipts, key)),
                             lambda key: {})
    confidence = calib["familywise"]["per_cell_confidence"]
    seed = calib["seed"]
    iterations = calib["iterations"]
    overall = ("decided" if all(r["verdict"]["status"] in
                                ("regression", "improvement", "noninferior")
                                for r in results) else "inconclusive")
    _save_json(args.out, dict(version=2, order=args.order, fixture=fixture_line,
                              calibration_sha256=sha256_file(args.calibration),
                              side=side, device=device,
                              reports_a=[r["report_sha256"] for r in a_receipts],
                              reports_b=[r["report_sha256"] for r in b_receipts],
                              familywise=calib["familywise"],
                              registered_confidence=calib["confidence"],
                              confidence=confidence, seed=seed,
                              iterations=iterations, cases=results,
                              overall=overall))
    for r in results:
        print(f"{json.dumps(r['key'], sort_keys=True)}  "
              f"verdict={r['verdict']['status']} aa={r['aa']['status']}")
    print("overall: " + overall)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="requires GPU lease held by caller")
    p = sub.add_parser("probe", help="measure one op on one side, max-cases=1")
    for parser in (r, p):
        for key in ("sides", "fixture", "out"):
            parser.add_argument("--" + key, required=True, type=Path)
        parser.add_argument("--case-plan", type=Path,
                            help="registered per-side/op full case keys; required for resume reuse")
        parser.add_argument("--device", required=True, help="HIP_VISIBLE_DEVICES")
        parser.add_argument("--timeout-s", required=True, type=float,
                            help="per-invocation wall timeout in seconds; no default")
        for key in ("seed", "bench-warm-ms", "bench-reps", "bench-flush"):
            parser.add_argument("--" + key, type=int)
    r.add_argument("--op", action="append", required=True)
    r.add_argument("--max-cases", type=int)
    r.add_argument("--repeat-a", action="store_true")
    r.add_argument("--resume", action="store_true")
    p.add_argument("--side", choices=("a", "b"), required=True)
    p.add_argument("--op", required=True)
    p.set_defaults(resume=False)
    s = sub.add_parser("sides", help="validate a v1 or v2 sides manifest and print side identities; card-free")
    s.add_argument("--file", required=True, type=Path)
    cl = sub.add_parser("cells", help="validate a cells.json logical mapping; card-free")
    cl.add_argument("--file", required=True, type=Path)
    cl.add_argument("--report-cases", type=Path,
                    help="JSON list of reported cell ids: names every unplanned and missing case")
    rc = sub.add_parser("receipt", help="convergence receipt for one report; card-free")
    rc.add_argument("--report", required=True, type=Path)
    rc.add_argument("--out", required=True, type=Path)
    aa = sub.add_parser("aa", help="freeze the A/A-derived noninferiority bound; card-free")
    aa.add_argument("--order", required=True)
    aa.add_argument("--a-report", action="append", required=True, type=Path)
    aa.add_argument("--quantile", required=True, type=float)
    aa.add_argument("--confidence", required=True, type=float,
                    help="registered overall coverage for all required cells")
    aa.add_argument("--drift-alpha", required=True, type=float)
    aa.add_argument("--seed", required=True, type=int)
    aa.add_argument("--iterations", required=True, type=int)
    aa.add_argument("--max-x-log", required=True, type=float,
                    help="registered measurement-resolution ceiling for x_log")
    aa.add_argument("--side", required=True,
                    help="sha256 artifact-identity digest of the measured side "
                         "(e.g. a v2 sides side_sha256)")
    aa.add_argument("--device", required=True,
                    help="comma list of card indices the AA was measured on")
    aa.add_argument("--cells", type=Path,
                    help="validated cells.json mapping: calibrate by logical cell, "
                         "binding the A provider's declared physical row (cross-"
                         "provider mode)")
    aa.add_argument("--out", required=True, type=Path)
    ab = sub.add_parser("abba",
                        help="paired-block A/B verdicts against a frozen calibration; card-free")
    ab.add_argument("--calibration", required=True, type=Path)
    ab.add_argument("--order", required=True)
    ab.add_argument("--a-report", action="append", required=True, type=Path)
    ab.add_argument("--b-report", action="append", required=True, type=Path)
    ab.add_argument("--side", required=True,
                    help="sha256 artifact-identity digest of the A side; must "
                         "match the calibration's registered side")
    ab.add_argument("--b-side",
                    help="sha256 artifact-identity digest of the B side "
                         "(cross-provider mode; with --cells)")
    ab.add_argument("--device", required=True,
                    help="comma list of card indices; must match the calibration")
    ab.add_argument("--cells", type=Path,
                    help="validated cells.json mapping: join the two providers' "
                         "reports by logical cell through their declared physical "
                         "rows (cross-provider mode; with --b-side)")
    ab.add_argument("--out", required=True, type=Path)
    for parser in (aa, ab):
        parser.add_argument("--scope", required=True, type=Path,
                            help="registered fixture digest, BDF and cache/thermal/power policy JSON")
    c = sub.add_parser("compare")
    c.add_argument("a", type=Path, help="report file or per-op report directory")
    c.add_argument("b", type=Path, help="report file or per-op report directory")
    c.add_argument("--again", type=Path, help="report file or per-op report directory")
    c.add_argument("--expected-op", action="append", help="include ops absent from both reports")
    c.add_argument("--graph", type=Path)
    c.add_argument("--rows", type=int, default=4)
    c.add_argument("--layers", type=int, default=0)
    c.add_argument("--draft-passes", type=int, default=3)
    c.add_argument("--out", type=Path, required=True, help="prefix (.md and .json)")
    for parser in (r, p, c):
        parser.add_argument("--emit-evidence", metavar="RUN_ID",
                            help="also write the work-root evidence bundle under "
                                 "evidence/RUN_ID next to the run (or compare out dir)")
    e = sub.add_parser("evidence", help="verify a bundle, or write its compact receipt")
    e.add_argument("run_dir", type=Path, help="work-root evidence bundle directory")
    e.add_argument("--verify", action="store_true")
    e.add_argument("--compact", action="store_true")
    e.add_argument("--out", type=Path, help="compact receipt destination (--compact)")
    b = sub.add_parser("budget", help="card-free run-budget estimate (pure math)")
    b.add_argument("--plan", required=True, type=Path, help="plan JSON (schema version 1)")
    b.add_argument("--probe", type=Path, help="probe receipt for the most expensive cell class")
    b.add_argument("--history", type=Path, help="per-geometry-class wall seconds history")
    b.add_argument("--power", type=Path, help="power receipt (watts_low/watts_high/source)")
    b.add_argument("--out", required=True, type=Path, help="estimate.json destination")
    args = ap.parse_args(argv)
    args._cli_argv = argv if argv is not None else sys.argv[1:]
    try:
        if args.command == "run":
            return run_sides(args)
        if args.command == "probe":
            return probe(args)
        if args.command == "sides":
            return cli_sides(args)
        if args.command == "cells":
            return cli_cells(args)
        if args.command == "receipt":
            return cli_receipt(args)
        if args.command == "aa":
            return cli_aa(args)
        if args.command == "abba":
            return cli_abba(args)
        if args.command == "evidence":
            return evidence_command(args)
        if args.command == "budget":
            return budget_command(args)
        a, provenances_a = load_reports(args.a)
        b, provenances_b = load_reports(args.b)
        again, provenances_again = load_reports(args.again) if args.again else (None, [])
        provenances = provenances_a + provenances_b + provenances_again
        if not provenances:
            raise ValueError("no reports on either side")
        if len(set(provenances)) != 1:
            raise ValueError("A, B and A-again reports name different fixtures")
        calls, missing = graph_calls(args.graph, a, args.rows, args.layers,
                                     args.draft_passes) if args.graph else (None, [])
        result = compare(a, b, again, calls)
        ops_a, ops_b = {k[0] for k in a}, {k[0] for k in b}
        if args.expected_op:
            validate_ops(args.expected_op)
        expected = set(args.expected_op or []) | manifest_expected_ops(args.a, args.b)
        result["missing_ops_a"] = sorted((ops_b | expected) - ops_a)
        result["missing_ops_b"] = sorted((ops_a | expected) - ops_b)
        if args.graph:
            result["graph_unmatched"] = missing
            result["graph"] = str(args.graph)
        rendered = markdown(result)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.with_suffix(".md").write_text(rendered, encoding="utf-8")
        args.out.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n",
                                                  encoding="utf-8")
        if getattr(args, "emit_evidence", None):
            _evidence_compare(args, result, provenances,
                              result.get("graph_unmatched") or [])
        print(rendered, end="")
        return 0
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print("kbench_ab: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
