#!/usr/bin/env python3
"""Card-free evidence bundle writer and run-budget math.

Design: docs/design/radiance-light-harness-ladder.md (3d/3e). A bundle is
RUN/{plan.json, manifest.json, progress.jsonl, cells.jsonl, raw/, summary.md,
sha256sums.txt} under a work-root directory. Every file lands by atomic
rename+fsync; a run that never reaches complete() has no sha256sums.txt, so
partial state is the absence of the final files, verified by verify_run.
The compact record carries no secret values and no host absolute paths.
The budget estimator is pure math: forecasts are flagged, never fabricated.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path

BUNDLE_FILES = ("plan.json", "manifest.json", "progress.jsonl", "cells.jsonl",
                "summary.md")
SUMS_NAME = "sha256sums.txt"
RAW_DIR = "raw"

_SECRET_COMPONENTS = {"TOKEN", "KEY", "SECRET", "PASSWORD", "PASSWD", "PASS",
                      "CRED", "CREDS", "AUTH", "AUTHORIZATION", "PRIVATE",
                      "APIKEY"}


def secret_key(name):
    """True when any name component names a credential; values are redacted."""
    return any(part.upper() in _SECRET_COMPONENTS
               for part in re.split(r"[^A-Za-z0-9]+", str(name)) if part)


# Absolute POSIX paths of two or more components embedded anywhere in a
# string. The lookbehind keeps URL schemes ("://host/x" -> no match) and
# single components (/tmp, /dev) untouched.
_ABS_PATH = re.compile(r"(?<![:\w/])(/(?:[A-Za-z0-9._~+@-]+/)*[A-Za-z0-9._~+@-]+)")


def _compact_path(value, base):
    """Compact host absolute paths: under base become relative, others keep
    only their basename. Applied to every string, including embedded paths."""
    if not isinstance(value, str):
        return value

    def replace(match):
        path = Path(match.group(0))
        # parts counts the leading "/" too: two name components (/a/b) is
        # the minimum we treat as a host path; /tmp, /dev pass through.
        if len(path.parts) < 3:
            return match.group(0)
        if base is not None:
            try:
                return str(path.resolve().relative_to(base))
            except ValueError:
                pass
        return path.name + " <abs>"

    if value.startswith("/") and "\n" not in value:
        return replace(re.match(r".*", value))
    return _ABS_PATH.sub(replace, value)


def sanitize_record(obj, base=None):
    """Recursively redact secret values and compact host absolute paths.

    base is the run directory: absolute paths under it become relative, other
    absolute paths (whole strings or embedded in text) keep only their
    basename. Everything else passes through unchanged.
    """
    if isinstance(obj, dict):
        return {key: ("<redacted>" if secret_key(key)
                      else sanitize_record(value, base))
                for key, value in obj.items()}
    if isinstance(obj, list):
        result = []
        redact_next = False
        for item in obj:
            if redact_next:
                result.append("<redacted>")
                redact_next = False
                continue
            if isinstance(item, str) and item.startswith("--"):
                key, sep, value = item.partition("=")
                if secret_key(key):
                    result.append(key + "=<redacted>" if sep else key)
                    redact_next = not sep
                    continue
            result.append(sanitize_record(item, base))
        return result
    if isinstance(obj, str):
        return _compact_path(obj, base)
    return obj


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())


def atomic_write(path, data):
    """Write bytes (or text) by temp file + fsync + rename + directory fsync."""
    path = Path(path)
    if isinstance(data, str):
        data = data.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp",
                               dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    dir_fd = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def append_line(path, line):
    """Atomically replace the JSONL snapshot after each completed record.

    One EvidenceRun owns the directory; concurrent writers are unsupported.
    """
    path = Path(path)
    previous = path.read_bytes() if path.exists() else b""
    atomic_write(path, previous + (line.rstrip("\n") + "\n").encode("utf-8"))


def _bundle_files(run_dir):
    return sorted(str(p.relative_to(run_dir))
                  for p in run_dir.rglob("*")
                  if p.is_file() and p != run_dir / SUMS_NAME)


def validate_plan(plan):
    """Schema version 1 checks for a bundle plan; returns problem strings."""
    if not isinstance(plan, dict):
        return ["plan: must be a JSON object"]
    problems = []
    if type(plan.get("version")) is not int or plan.get("version") != 1:
        problems.append("plan.version: must be 1")
    run_id = plan.get("run_id")
    if "run_id" in plan and (not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id)):
        problems.append("plan.run_id: must be a nonempty string when present")
    for key in ("cells", "cards"):
        value = plan.get(key)
        if key in plan and (not isinstance(value, list) or (not value and not (key == "cards" and plan.get("level") == "L0"))):
            problems.append("plan." + key + ": must be a nonempty list")
    return problems


def validate_manifest(manifest):
    """Schema version 1 checks for a bundle manifest; returns problem strings."""
    if not isinstance(manifest, dict):
        return ["manifest: must be a JSON object"]
    problems = []
    if manifest.get("version") != 1:
        problems.append("manifest.version: must be 1")
    if manifest.get("result") not in ("pass", "nonpass"):
        problems.append("manifest.result: must be pass or nonpass")
    cells = manifest.get("cells")
    if (not isinstance(cells, dict)
            or not all(type(cells.get(key)) is int and cells[key] >= 0
                       for key in ("completed", "failed", "skipped"))):
        problems.append("manifest.cells: must count completed and failed")
    return problems


class EvidenceRun:
    """One work-root RUN bundle. complete() is the only writer of the final
    manifest, summary and hash list; crash anywhere before and the bundle is
    verifiably partial (no sha256sums.txt)."""

    def __init__(self, run_dir, plan):
        problems = validate_plan(plan)
        if problems:
            raise ValueError("; ".join(problems))
        run_id = str(plan.get("run_id", ""))
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id):
            raise ValueError("plan.run_id: must be a safe single name")
        self.run_dir = Path(run_dir).resolve()
        self.plan = sanitize_record(plan, base=self.run_dir)
        self.completed_cells = 0
        self.failed_cells = 0
        self.skipped_cells = 0
        # A fresh attempt owns a fresh directory. Never truncate another attempt.
        self.run_dir.mkdir(parents=True, exist_ok=False)
        (self.run_dir / RAW_DIR).mkdir()
        self.finished = False
        atomic_write(self.run_dir / "progress.jsonl", "")
        atomic_write(self.run_dir / "cells.jsonl", "")
        atomic_write(self.run_dir / "plan.json",
                     json.dumps(self.plan, indent=2, sort_keys=True) + "\n")

    def _open(self):
        if self.finished:
            raise ValueError("bundle already completed")

    def add_progress(self, record):
        self._open()
        append_line(self.run_dir / "progress.jsonl",
                    json.dumps(sanitize_record(record, base=self.run_dir),
                               sort_keys=True))

    _DONE = ("ok", "indistinguishable", "equal", "A faster", "B faster")
    _PROBLEM = ("failed", "timed_out", "invalid", "untimed", "unverified",
                "noise-unavailable", "missing-a", "missing-b")

    def add_cell(self, record):
        self._open()
        status = record.get("status")
        if status in self._DONE:
            counter = "completed_cells"
        elif status in self._PROBLEM:
            counter = "failed_cells"
        elif status == "skipped":
            counter = "skipped_cells"
        else:
            raise ValueError("unknown cell status: " + str(status))
        append_line(self.run_dir / "cells.jsonl",
                    json.dumps(sanitize_record(record, base=self.run_dir),
                               sort_keys=True))

        setattr(self, counter, getattr(self, counter) + 1)

    def add_raw(self, path, name=None):
        """Copy one raw artifact into raw/ (atomic); returns its run-relative path."""
        self._open()
        name = name or Path(path).name
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
            raise ValueError("raw name must be a safe single name")
        dest = self.run_dir / RAW_DIR / name
        if dest.exists():
            raise ValueError("duplicate raw name: " + name)
        atomic_write(dest, Path(path).read_bytes())
        return str(dest.relative_to(self.run_dir))

    def _sums_text(self):
        return "\n".join(sha256_file(self.run_dir / rel) + "  " + rel
                         for rel in _bundle_files(self.run_dir)) + "\n"

    def complete(self, result, summary_lines, manifest_extra=None):
        """Write manifest.json, summary.md and sha256sums.txt (in that order).

        result is the run outcome: "pass" or "nonpass"; the bundle itself is
        durable either way. manifest_extra carries counts/flags.
        """
        self._open()
        if result not in ("pass", "nonpass"):
            raise ValueError("result must be pass or nonpass")
        if self.failed_cells or self.skipped_cells or not self.completed_cells:
            result = "nonpass"
        manifest = dict(version=1, run_id=str(self.plan.get("run_id",
                                                           self.run_dir.name)),
                        level=self.plan.get("level"), result=result,
                        cells=dict(completed=self.completed_cells,
                                   failed=self.failed_cells,
                                   skipped=self.skipped_cells),
                        generated_by="kbench_evidence")
        if manifest_extra and set(manifest_extra) & set(manifest):
            raise ValueError("manifest extras cannot replace core fields")
        if manifest_extra:
            manifest.update(sanitize_record(manifest_extra, base=self.run_dir))
        atomic_write(self.run_dir / "manifest.json",
                     json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        body = "\n".join(sanitize_record(str(line), base=self.run_dir)
                         for line in summary_lines)
        atomic_write(self.run_dir / "summary.md",
                     "# Run " + manifest["run_id"] + " — " + result + "\n\n" + body + "\n")
        sums = self._sums_text()
        # A final rename may succeed even if its directory fsync raises.
        # Seal before publication so that failure cannot leave a mutable final bundle.
        self.finished = True
        atomic_write(self.run_dir / SUMS_NAME, sums)
        return self.run_dir / SUMS_NAME


def verify_run(run_dir):
    """Re-hash every listed file and check presence and listing.

    Returns problem strings, empty when healthy. A missing sha256sums.txt is
    reported as one problem (the run never completed), not an exception.
    """
    run_dir = Path(run_dir)
    sums_path = run_dir / SUMS_NAME
    if not sums_path.is_file():
        return ["incomplete: " + SUMS_NAME + " missing (run never completed)"]
    lines = [line for line in sums_path.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    problems = []
    listed = set()
    for line in lines:
        parts = line.split("  ", 1)
        if len(parts) != 2:
            problems.append("malformed: sha256sums.txt line")
            continue
        digest, rel = parts
        if (not re.fullmatch(r"[0-9a-f]{64}", digest)
                or Path(rel).is_absolute() or ".." in Path(rel).parts
                or rel in listed):
            problems.append("malformed: sha256sums.txt entry")
            continue
        listed.add(rel)
        path = run_dir / rel
        if path.is_symlink() or not path.resolve().is_relative_to(run_dir.resolve()):
            problems.append("unsafe: " + rel)
            continue
        if not path.is_file():
            problems.append("missing: " + rel)
            continue
        if sha256_file(path) != digest:
            problems.append("mismatch: " + rel)
    on_disk = {str(p.relative_to(run_dir))
               for p in run_dir.rglob("*") if p.is_file() and p != run_dir / SUMS_NAME}
    for rel in sorted(on_disk - listed):
        problems.append("unlisted: " + rel)
    for rel in BUNDLE_FILES:
        if rel not in listed and rel not in on_disk:
            problems.append("absent: " + rel)
    plan_path = run_dir / "plan.json"
    if plan_path.is_file():
        try:
            problems.extend(validate_plan(json.loads(plan_path.read_text(encoding="utf-8"))))
        except (OSError, ValueError):
            problems.append("malformed: plan.json")
    manifest_path = run_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            problems.append("malformed: manifest.json")
        else:
            problems.extend(validate_manifest(manifest))
            counts = dict(completed=0, failed=0, skipped=0)
            try:
                for line in (run_dir / "cells.jsonl").read_text(encoding="utf-8").splitlines():
                    cell = json.loads(line)
                    status = cell.get("status")
                    if status in EvidenceRun._DONE:
                        counts["completed"] += 1
                    elif status in EvidenceRun._PROBLEM:
                        counts["failed"] += 1
                    elif status == "skipped":
                        counts["skipped"] += 1
                    else:
                        raise ValueError("unknown cell status")
                if isinstance(manifest, dict) and manifest.get("cells") != counts:
                    problems.append("manifest.cells: differs from cells.jsonl")
                if isinstance(manifest, dict) and manifest.get("result") == "pass" and (
                        counts["failed"] or counts["skipped"] or not counts["completed"]):
                    problems.append("manifest.result: pass without complete successful cells")
                for line in (run_dir / "progress.jsonl").read_text(encoding="utf-8").splitlines():
                    if not isinstance(json.loads(line), dict):
                        raise ValueError("progress record is not an object")
            except (OSError, ValueError, AttributeError):
                problems.append("malformed: cells.jsonl or progress.jsonl")
    return problems


def compact_record(run_dir, out_dir):
    """Write the portable receipt.json + README.md for one bundle.

    The receipt re-hashes every file itself (the manifest separately), so it
    is valid for partial bundles too: status is "complete" only when
    verify_run is clean. Both files are sanitized; a healthy receipt contains
    no host absolute paths.
    """
    run_dir = Path(run_dir).resolve()
    files = {}
    for path in sorted(run_dir.rglob("*")):
        if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(run_dir) and path != run_dir / SUMS_NAME:
            files[str(path.relative_to(run_dir))] = sha256_file(path)
    manifest = {}
    if "manifest.json" in files:
        try:
            manifest = json.loads((run_dir / "manifest.json")
                                  .read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = {}
    problems = verify_run(run_dir)
    receipt = sanitize_record(dict(
        version=1, run_id=str(manifest.get("run_id", run_dir.name)),
        level=manifest.get("level"), result=manifest.get("result"),
        cells=manifest.get("cells"),
        status="complete" if not problems else "partial",
        problems=problems, files=files,
        manifest_sha256=files.get("manifest.json"),
        generated_by="kbench_evidence.compact_record"), base=run_dir)
    out_dir = Path(out_dir).resolve()
    if out_dir.is_relative_to(run_dir):
        raise ValueError("compact output must be outside the bundle")
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write(out_dir / "receipt.json",
                 json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    body = []
    summary_path = run_dir / "summary.md"
    if summary_path.is_file():
        body.append(summary_path.read_text(encoding="utf-8").strip())
    body.append("## Files\n")
    body.extend("- " + rel + " `sha256:" + digest[:12] + "`"
                for rel, digest in sorted(files.items()))
    if problems:
        body.append("## Problems\n")
        body.extend("- " + problem for problem in problems)
    atomic_write(out_dir / "README.md",
                 "# Evidence " + receipt["run_id"] + " ("
                 + receipt["status"] + ")\n\n" + sanitize_record("\n".join(body), base=run_dir) + "\n")
    return out_dir / "receipt.json"


# ---------------------------------------------------------------------------
# Run-budget estimator: pure math over plan, probe and history receipts.
#

def nonnegative(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(name + " must be a finite nonnegative number")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(name + " must be a finite nonnegative number")
    return value


def empirical_p90(values):
    """Empirical 90th percentile by order statistic; no interpolation."""
    if not values:
        raise ValueError("empirical_p90 needs at least one observation")
    ordered = sorted(nonnegative(v, "history wall_s") for v in values)
    index = min(len(ordered) - 1, max(0, math.ceil(0.9 * len(ordered)) - 1))
    return ordered[index]


def board_kwh(bdf_minutes, watts_low, watts_high):
    """Board energy from card-minutes and watts: kWh = BDF-minutes * W / 60000."""
    if watts_low is None or watts_high is None:
        return None, None
    bdf_minutes = nonnegative(bdf_minutes, "bdf_minutes")
    watts_low = nonnegative(watts_low, "watts_low")
    watts_high = nonnegative(watts_high, "watts_high")
    if watts_low > watts_high:
        raise ValueError("watts_low exceeds watts_high")
    # 60 minutes/hour * 1000 watts/kilowatt.
    return (bdf_minutes * watts_low / 60000.0, bdf_minutes * watts_high / 60000.0)


def estimate_budget(plan, probe=None, history=None, power=None):
    """Card-free forecast from plan structure and measured inputs.

    per-case wall seconds (already including warm and process overhead) come
    from the probe of the most expensive expected cell, else the empirical
    p90 of the same geometry class in history, else the cell is flagged
    unobserved and contributes nothing — never a guessed number. L0 uses zero
    card minutes and reports build CPU minutes separately.

    Measurement count per cell = check passes (one per arm) + 2 windows per
    A/A block + 4 windows per AB block; setup_s and cooldown_s scale with the
    number of blocks; cleanup_s and buffer_s are one-shot plan fields.
    """
    problems = validate_plan(plan)
    if problems:
        raise ValueError("budget: " + "; ".join(problems))
    for name, value in (("probe", probe), ("history", history), ("power", power)):
        if value is not None and not isinstance(value, dict):
            raise ValueError(name + " must be an object")
    for key in ("cells", "cards"):
        value = plan.get(key)
        if not isinstance(value, list) or (not value and not (key == "cards" and plan.get("level") == "L0")):
            problems.append("plan." + key + ": must be a nonempty list")
    if problems:
        raise ValueError("budget: " + "; ".join(problems))
    if plan.get("parallelism", 1) != 1:
        raise ValueError("only serial shared-card schedules are supported")
    cells = plan["cells"]
    cards = plan["cards"]
    def count(key, default):
        value = plan.get(key, default)
        if type(value) is not int or value < 0:
            raise ValueError(key + " must be a nonnegative integer")
        return value
    # Default two arms: baseline and candidate, one check pass each.
    arms = count("arms", 2)
    aa_blocks = count("aa_blocks", 0)
    ab_blocks = count("ab_blocks", 0)
    if arms != 2:
        raise ValueError("AA/ABBA estimator requires exactly two arms")
    if any(not isinstance(card, str) or not card for card in cards):
        raise ValueError("cards must be nonempty physical identifiers")
    if len(set(cards)) != len(cards):
        raise ValueError("cards must identify distinct physical cards")
    history = history or {}
    flags = []
    unobserved = []
    per_cell = {}
    for cell in cells:
        if not isinstance(cell, dict) or not isinstance(cell.get("id"), str) or not cell["id"]:
            raise ValueError("each cell requires a nonempty id")
        cell_id = cell["id"]
        if cell_id in per_cell:
            raise ValueError("duplicate cell id: " + cell_id)
        cell_class = cell.get("geometry_class")
        if not isinstance(cell_class, str) or not cell_class:
            raise ValueError("each cell requires a geometry_class")
        wall = None
        architecture = cell.get("architecture", plan.get("architecture"))
        class_history = history if architecture is None else history.get(architecture, {})
        if probe is not None and probe.get("geometry_class") == cell_class \
                and probe.get("architecture") == architecture and probe.get("wall_s") is not None:
            wall = nonnegative(probe["wall_s"], "probe wall_s")
        elif cell_class in class_history and class_history[cell_class]:
            wall = empirical_p90(class_history[cell_class])
        if wall is None:
            unobserved.append(cell_id)
        per_cell[cell_id] = wall
    positions = 2 * aa_blocks + 4 * ab_blocks + arms
    measurement_s = sum(w for w in per_cell.values() if w is not None) * positions
    setup_s = (aa_blocks + ab_blocks) * nonnegative(plan.get("setup_s", 0.0), "setup_s")
    cooldown_s = (aa_blocks + ab_blocks) * nonnegative(plan.get("cooldown_s", 0.0), "cooldown_s")
    transfer_s = nonnegative(plan.get("transfer_s", 0.0), "transfer_s")
    cleanup_s = nonnegative(plan.get("cleanup_s", 0.0), "cleanup_s")
    buffer_s = nonnegative(plan.get("buffer_s", 0.0), "buffer_s")
    total_s = measurement_s + setup_s + transfer_s + cooldown_s + cleanup_s + buffer_s
    wall_minutes = total_s / 60.0
    level = str(plan.get("level", "L1"))
    build_cpu_minutes = nonnegative(plan.get("build_cpu_s", 0.0), "build_cpu_s") / 60.0
    if level == "L0":
        bdf_minutes = 0.0
        cpu_minutes = wall_minutes + build_cpu_minutes
    else:
        cpu_minutes = build_cpu_minutes
        bdf_minutes = wall_minutes * len(cards)
    watts_low = watts_high = None
    power_source = None
    if power is not None:
        watts_low = power.get("watts_low")
        watts_high = power.get("watts_high")
        power_source = power.get("source", "scenario")
    kwh_low, kwh_high = board_kwh(bdf_minutes, watts_low, watts_high)
    if kwh_low is None:
        flags.append("no power receipt: kWh unknown (scenario watts may be supplied)")
    if unobserved:
        flags.append("no observation for cell(s): " + ", ".join(unobserved))
    if not all(math.isfinite(v) for v in (total_s, bdf_minutes, cpu_minutes)) or (kwh_high is not None and not math.isfinite(kwh_high)):
        raise ValueError("budget arithmetic overflow")
    flags.append("serial shared-card schedule; per-case wall includes process/warm overhead; build CPU time off-card")
    if level not in ("L0", "L1", "L2", "L3"):
        raise ValueError("L4 lifecycle forecasting is not supported")
    return dict(version=1, level=level, cards=list(cards),
                per_cell_s=per_cell,
                phases_s=dict(measurement=measurement_s, setup=setup_s,
                              cooldown=cooldown_s, transfer=transfer_s, cleanup=cleanup_s,
                              buffer=buffer_s),
                total_s=total_s, wall_minutes=wall_minutes,
                bdf_minutes=bdf_minutes, cpu_minutes=cpu_minutes,
                kwh=dict(low=kwh_low, high=kwh_high, source=power_source)
                if kwh_low is not None else None,
                unobserved_cells=unobserved, flags=flags,
                status="ok" if not unobserved else "incomplete")


def load_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("unreadable JSON " + str(path) + ": " + str(exc)) from exc
