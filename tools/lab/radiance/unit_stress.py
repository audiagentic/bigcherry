"""Card stress for the Radiance unit harness.

Does not acquire a GPU lease or apply power settings. The external power owner
must have applied a profile before the lease-held command is launched.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

# Family order matters: exercise the prefill GEMMs before the shorter kernels.
ORDER = ("step_coverage", "iq8r", "i8a8", "attn_prefill_i8", "gdn_scan",
         "attn_decode_i8", "gdn_state", "rmsnorm", "head_i8",
         "greedy_argmax", "kv_transfer")


def selected_cases(policy: dict, uh) -> str:
    """Choose native selftest geometries from the checked-in family matrix."""
    if "cases" in policy:
        return uh.hash_cases(policy)
    shapes = policy["shapes"]
    rows = sorted(set(policy["rows"]))
    n, k = max(shapes, key=lambda shape: shape[0] * shape[1])
    ms = sorted({rows[len(rows) // 2], rows[-1]})
    return ",".join(f"{n}:{k}:{m}" for m in ms)


def update_cases(family: dict, hashes: dict[str, str], elapsed: float,
                 reference: dict[str, str] | None = None) -> list[str]:
    """Pure accumulation, used by the real runner and fake-runner tests."""
    expected = set(family["cases"])
    if expected and set(hashes) != expected:
        return [(f"case inventory changed: missing={sorted(expected - hashes.keys())}; "
                 f"extra={sorted(hashes.keys() - expected)}")]
    if reference is not None and set(hashes) != set(reference):
        return [(f"stock case inventory differs: missing={sorted(reference.keys() - hashes.keys())}; "
                 f"extra={sorted(hashes.keys() - reference.keys())}")]
    mismatches = []
    for name, digest in sorted(hashes.items()):
        row = family["cases"].setdefault(name, {
            "iterations": 0, "mismatches": 0, "first_mismatch_seconds": None,
            "first_hash": digest,
            "reference_hash": reference.get(name) if reference is not None else None,
        })
        row["iterations"] += 1
        row["last_hash"] = digest
        if digest != row["first_hash"] or (
                reference is not None and digest != reference[name]):
            row["mismatches"] += 1
            if row["first_mismatch_seconds"] is None:
                row["first_mismatch_seconds"] = round(elapsed, 3)
            mismatches.append(f"{name}: baseline={row['first_hash']} "
                              f"stock={row['reference_hash']} now={digest}")
    family["iterations"] += 1
    return mismatches


def parse_hammer(output: str, row: str) -> tuple[dict, list[str]]:
    """Strict one-process transcript: one baseline, monotone check records, one footer."""
    errors = [line for line in output.splitlines() if re.match(
        r"^\s*(?:FAIL|not ok|HAMMERFAIL)\b", line, re.I)]
    result = {"baseline": None, "checks": [], "done": None}
    for line in output.splitlines():
        if not line.startswith(("HAMMERBASE ", "HAMMERCHECK ", "HAMMERDONE ")):
            continue
        fields = line.split()
        if len(fields) < 2 or fields[1] != row:
            errors.append("unexpected hammer row: " + line)
            continue
        try:
            if fields[0] == "HAMMERBASE" and len(fields) == 3:
                if result["baseline"] is not None or not re.fullmatch(r"[0-9a-f]{16}", fields[2]):
                    raise ValueError("baseline")
                result["baseline"] = fields[2]
            elif fields[0] == "HAMMERCHECK" and len(fields) == 5:
                launches, elapsed = int(fields[2]), float(fields[3])
                if (launches < 1 or elapsed < 0 or not math.isfinite(elapsed) or
                        not re.fullmatch(r"[0-9a-f]{16}", fields[4])):
                    raise ValueError("check")
                if result["checks"] and (launches <= result["checks"][-1][0] or elapsed < result["checks"][-1][1]):
                    raise ValueError("unordered check")
                result["checks"].append((launches, elapsed, fields[4]))
            elif fields[0] == "HAMMERDONE" and len(fields) == 8:
                if result["done"] is not None:
                    raise ValueError("duplicate footer")
                failed, launches, checks = map(int, fields[2:5])
                us, depth, elapsed = float(fields[5]), int(fields[6]), float(fields[7])
                if (failed not in (0, 1) or launches < 0 or checks < 0 or
                        not (us > 0 and math.isfinite(us) and depth > 0 and elapsed >= 0 and math.isfinite(elapsed))):
                    raise ValueError("bad footer")
                result["done"] = {"failed": failed, "launches": launches, "checks": checks,
                                  "per_launch_us": us, "queue_depth": depth, "elapsed_seconds": elapsed}
            else:
                raise ValueError("malformed record")
        except (ValueError, IndexError):
            errors.append("malformed hammer record: " + line)
    if result["baseline"] is None or result["done"] is None:
        errors.append("missing hammer baseline or completion")
    elif (result["done"]["checks"] != len(result["checks"]) or
          (result["checks"] and result["done"]["launches"] != result["checks"][-1][0] and
           not result["done"]["failed"])):
        errors.append("hammer footer does not match check inventory")
    return result, errors


def read_telemetry(bdf: str) -> dict:
    """Use existing approved read-only hardware probes, never a power writer."""
    from bigcherry.hardware import power_probe, gpu_power
    from bigcherry.hardware.ai_probe import snapshot, telemetry_sample
    state, hwmon = snapshot(bdf)
    sensors = telemetry_sample(hwmon, bdf)
    for name in ("temp1_input", "temp2_input"):
        obs = power_probe.read_int(hwmon / name, unit="mC")
        sensors[name] = {"value": obs.value, "status": obs.status, "unit": "mC"}
    return {"power_state": gpu_power.read_state(bdf, "amdgpu", str(hwmon)).to_json(),
            "controls": state["controls"], "sensors": sensors,
            "device_identity": state["identity"], "default_cap_uw": state["default_cap_uw"]}


def load_builds(out: Path, build_dirs: list[Path] | None, uh) -> tuple[str, dict]:
    supplied = build_dirs is not None and bool(build_dirs)
    candidates = [Path(p) for p in build_dirs] if supplied else [
        p.parent for p in sorted(out.glob("*/build.json"))]
    if not supplied and (out / "build.json").is_file():
        candidates.append(out)
    if not candidates:
        raise uh.HarnessError("stress needs --build BUILD_DIR (repeat), or OUT/*/build.json")
    states = {}
    archs = set()
    policies = uh.families()
    for folder in candidates:
        state = json.loads((folder / "build.json").read_text(encoding="utf-8"))
        name, arch = state.get("family"), state.get("arch")
        if name not in policies or name in states:
            raise uh.HarnessError(f"stress needs distinct configured family builds: {name}")
        if "hash" not in policies[name]:
            raise uh.HarnessError(f"{name} has no selftest hash policy")
        uh.require_artifacts(state)
        states[name] = state
        archs.add(arch)
    if len(archs) != 1:
        raise uh.HarnessError("stress builds must all target one architecture; select --build paths")
    arch = next(iter(archs))
    return arch, dict(sorted(states.items(), key=lambda item: (
        ORDER.index(item[0]) if item[0] in ORDER else len(ORDER), item[0])))


def check_stock(reference: Path | None, *, bdf: str, arch: str, states: dict, uh) -> dict | None:
    if reference is None:
        return None
    record = json.loads(reference.read_text(encoding="utf-8"))
    if (record.get("status"), record.get("verdict"), record.get("bdf"), record.get("arch")) != (
            "complete", "PASS", bdf, arch):
        raise uh.HarnessError("stock reference must PASS on the same physical card and architecture")
    if set(record.get("families", {})) != set(states):
        raise uh.HarnessError("stock reference families differ from this run")
    observed = record.get("power_state_first") or {}
    controls = observed.get("controls") or {}
    default_cap = observed.get("default_cap_uw")
    if (controls.get("vddgfx_offset_mv") != 0 or
            controls.get("sclk_offset_mhz") not in (None, 0) or
            (arch == "gfx1201" and controls.get("sclk_offset_mhz") != 0) or
            type(default_cap) is not int or default_cap <= 0 or
            controls.get("power_cap_w") != default_cap):
        raise uh.HarnessError(
            "stock reference lacks zero VDDGFX/shader offsets and factory power-cap readback")
    for name, state in states.items():
        other = record["families"][name]
        if other.get("artifact_sha256") != state["artifact_sha256"]:
            raise uh.HarnessError(f"stock reference artifact fingerprint differs for {name}")
        if not other.get("cases") or any(c.get("iterations", 0) < 2 for c in other["cases"].values()):
            raise uh.HarnessError(f"stock reference has insufficient completed cases for {name}")
    return record


def stage_stress(out: Path, *, bdf: str, minutes: float, reference: Path | None,
                 build_dirs: list[Path] | None, workers: int | None,
                 telemetry_seconds: float, uh, hammer: bool = False,
                 check_seconds: float | None = None, calibrate_iterations: int | None = None,
                 min_mean_power_fraction: float | None = None,
                 burst: bool = False, burst_duty: float | None = None,
                 burst_period_ms: float | None = None, coverage: bool = False,
                 dma_mib: int | None = None) -> dict:
    if not math.isfinite(minutes) or minutes <= 0:
        raise uh.HarnessError("--minutes must be a positive finite number")
    if not math.isfinite(telemetry_seconds) or telemetry_seconds <= 0:
        raise uh.HarnessError("--telemetry-seconds must be a positive finite number")
    if (min_mean_power_fraction is None or not math.isfinite(min_mean_power_fraction) or
            not 0 < min_mean_power_fraction <= 1):
        raise uh.HarnessError("--min-mean-power-fraction must be explicitly set in (0, 1]")
    if hammer and not burst and (check_seconds is None or not math.isfinite(check_seconds) or check_seconds <= 0):
        raise uh.HarnessError("--check-seconds must be explicitly positive for --hammer")
    if hammer and (type(calibrate_iterations) is not int or calibrate_iterations < 1):
        raise uh.HarnessError("--calibrate-iterations must be explicitly positive for --hammer")
    if burst and (not hammer or burst_duty is None or burst_period_ms is None or
                  not math.isfinite(burst_duty) or not 0 < burst_duty < 1 or
                  not math.isfinite(burst_period_ms) or burst_period_ms <= 0):
        raise uh.HarnessError("--burst requires --hammer, --burst-duty in (0,1) and positive --burst-period-ms")
    if not burst and (burst_duty is not None or burst_period_ms is not None or
                      coverage or dma_mib is not None):
        raise uh.HarnessError("burst parameters, coverage and DMA require --burst")
    if dma_mib is not None and (type(dma_mib) is not int or dma_mib <= 0 or
                                dma_mib > (2**63-1) // (1024*1024)):
        raise uh.HarnessError("--dma-mib must fit a positive signed 64-bit byte count")
    if not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", bdf):
        raise uh.HarnessError("explicit canonical physical BDF required")
    if (out / "stress.json").exists():
        raise uh.HarnessError("stress.json exists; select another output directory")

    # No implicit lease acquisition or power mutations in this tool.
    from bigcherry.hardware import lease
    if not lease.held_by_this_process():
        raise uh.HarnessError("GPU lease not verified")
    arch, states = load_builds(out, build_dirs, uh)
    device = (uh.device_index(arch, bdf), bdf)
    count = workers if workers is not None else min(len(states), os.cpu_count() or 1)
    if type(count) is not int or not 1 <= count <= len(states):
        raise uh.HarnessError("--workers must be 1..number of selected built families")
    specs = uh.families()
    if hammer:
        if count != len(states):
            raise uh.HarnessError("--hammer needs one persistent worker per selected family build")
        unsupported = sorted(name for name in states if "hammer" not in specs[name])
        if unsupported:
            raise uh.HarnessError("no safe hammer fixture for: " + ", ".join(unsupported))
        for name, state in states.items():
            # An older built selftest cannot emit HAMMERDONE, even if it links.
            if b"HAMMERDONE " not in Path(state["selftest"]).read_bytes():
                raise uh.HarnessError(f"{name}: selftest lacks hammer entry; rebuild family")
    if coverage and (set(states) != {"step_coverage"} or count != 1):
        raise uh.HarnessError("--coverage needs exactly the step_coverage build and one worker")
    if "step_coverage" in states and not coverage:
        raise uh.HarnessError("step_coverage requires --coverage")
    stock = check_stock(reference, bdf=bdf, arch=arch, states=states, uh=uh)
    if hammer and stock:
        if stock.get("burst", False) != burst or stock.get("coverage", False) != coverage:
            raise uh.HarnessError("stock stress mode differs")
        if not stock.get("hammer"):
            raise uh.HarnessError("hammer requires a stock hammer reference, not a subprocess selftest reference")
        expected = {"workers": count, "minutes": minutes, "target_check_seconds": check_seconds if not burst else None,
                    "calibrate_iterations": calibrate_iterations,
                    "min_mean_power_fraction": min_mean_power_fraction,
                    "burst": burst, "burst_duty": burst_duty,
                    "burst_period_ms": burst_period_ms, "coverage": coverage,
                    "dma_mib": dma_mib}
        differences = [key for key, value in expected.items() if stock.get(key) != value]
        if differences:
            raise uh.HarnessError("hammer stock workload parameters differ: " + ", ".join(differences))
    report = {
        "status": "incomplete", "verdict": "NONPASS", "arch": arch, "bdf": bdf,
        "minutes": minutes, "workers": count, "telemetry_seconds": telemetry_seconds,
        "hammer": hammer, "burst": burst, "burst_duty": burst_duty,
        "burst_period_ms": burst_period_ms, "coverage": coverage, "dma_mib": dma_mib,
        "target_check_seconds": check_seconds if hammer and not burst else None,
        "calibrate_iterations": calibrate_iterations if hammer else None,
        "min_mean_power_fraction": min_mean_power_fraction, "load_qualified": False,
        "reference": str(reference) if reference is not None else None,
        "telemetry_log": "stress-telemetry.jsonl", "iterations": 0, "failures": [],
        "power_state_first": None, "power_state_last": None, "telemetry_samples": 0,
        "power_sustained_observation": {"samples": 0, "peak_power_w": None,
                                         "mean_power_w": None, "cap_ratio_samples": 0,
                                         "peak_fraction_of_cap": None, "mean_fraction_of_cap": None},
        "peak_temperature_mc_by_sensor": {},
        "families": {name: {
            "iterations": 0, "cases": {}, "artifact_sha256": state["artifact_sha256"],
            "case": specs[name]["case"], "stress_shapes": selected_cases(specs[name]["hash"], uh),
        } for name, state in states.items()},
    }
    out.mkdir(parents=True, exist_ok=True)
    def save() -> None:
        # Keep the last complete status readable even if the controller dies during a write.
        temp = out / "stress.json.tmp"
        temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, out / "stress.json")
    save()  # Saved before any GPU processes launch.
    started = time.monotonic()
    deadline = started + minutes * 60.0
    stop = threading.Event()
    rotation = deque(states)
    sequence = 0
    deadline_recorded = False

    def start_child(pool: ThreadPoolExecutor, name: str):
        nonlocal sequence
        sequence += 1
        state = states[name]
        env = uh.selftest_env(arch, device, {
            "UH_DET_GENERIC": "1", "UH_HASH_CASES": selected_cases(specs[name]["hash"], uh)})
        remaining = max(1, math.ceil(deadline - time.monotonic()))
        argv = ["--case", specs[name]["case"]]
        if hammer:
            # Output is validated by the batch digest path; avoid hashing every
            # generic fixture tensor during the one-time setup.
            env.pop("UH_DET_GENERIC", None)
            policy = specs[name]["hammer"]
            row = policy["row"]
            if burst:
                env["UH_HAMMER_BURST_DUTY"] = str(burst_duty)
                env["UH_HAMMER_BURST_PERIOD_MS"] = str(burst_period_ms)
                if coverage:
                    env["UH_HAMMER_COVERAGE"] = "1"
                if dma_mib is not None:
                    env["UH_HAMMER_DMA_BYTES"] = str(dma_mib * 1024 * 1024)
            env.update(UH_HAMMER_ROW=row, UH_HAMMER_SECONDS=str(minutes * 60.0),
                       UH_HAMMER_CHECK_SECONDS=str(check_seconds),
                       UH_HAMMER_CALIB_ITERS=str(calibrate_iterations))
            if policy["kind"] == "iq8r":
                n, k = specs[name]["hash"]["tail_shape"]
                m = max(specs[name]["hash"]["tail_rows"])
                env["UH_HAMMER_SHAPE"] = f"{n}:{k}:{m}"
                env["UH_HASH_CASES"] = env["UH_HAMMER_SHAPE"]
            elif policy["kind"] == "perfw8":
                n, k = max((tuple(p) for p in specs[name]["replay"]["shapes"]),
                           key=lambda p: p[0] * p[1])
                m = max(specs[name]["replay"]["rows_m"])
                argv = ["--perfw8", str(n), str(k), str(m), str(calibrate_iterations)]
            elif policy["kind"] in ("attention", "coverage"):
                if policy["kind"] == "coverage":
                    policy = specs[policy["geometry_family"]]["hammer"]
                env["UH_HAMMER_Q"] = str(policy["query_rows"])
                env["UH_HAMMER_CTX"] = str(policy["context"])
            else:
                raise uh.HarnessError(f"{name}: unsupported hammer kind")
            report["families"][name]["hammer_geometry"] = {
                "row": row, "kind": policy["kind"], "q": env.get("UH_HAMMER_Q"),
                "ctx": env.get("UH_HAMMER_CTX"), "shape": env.get("UH_HAMMER_SHAPE"),
                "perf_args": argv if policy["kind"] == "perfw8" else None,
            }
            # Per-process fixture setup is outside the measured hammer interval.
            remaining = math.ceil(minutes * 120.0)
        fut = pool.submit(uh.run_selftest, Path(state["selftest"]), Path(state["plugin"]),
                          argv, env, remaining, stop_event=stop)
        return fut, (name, sequence, time.monotonic())

    last_sample = float("-inf")
    def sample(file) -> None:
        nonlocal last_sample
        now = time.monotonic()
        if now - last_sample < telemetry_seconds:
            return
        last_sample = now
        try:
            values = read_telemetry(bdf)
        except Exception as exc:  # noqa: BLE001 - preserve unexpected probe errors as evidence
            values = {"unavailable": repr(exc)}
        report["telemetry_samples"] += 1
        if "controls" in values:
            observed = {key: values.get(key) for key in
                        ("controls", "device_identity", "default_cap_uw", "power_state")}
            if report["power_state_first"] is None:
                report["power_state_first"] = observed
            elif report["power_state_first"] != observed and not stop.is_set():
                report["failures"].append("observed power controls or card identity changed")
                stop.set()
            report["power_state_last"] = observed
        sensors = values.get("sensors") or {}
        power_reading = sensors.get("power1_average") or {}
        cap = (values.get("controls") or {}).get("power_cap_w")
        power_uw = power_reading.get("value")
        if power_reading.get("status") == "supported" and type(power_uw) is int and power_uw > 0:
            agg = report["power_sustained_observation"]
            agg["samples"] += 1
            watts = power_uw / 1_000_000
            agg["peak_power_w"] = max(agg["peak_power_w"] or 0.0, watts)
            avg = agg["mean_power_w"]
            agg["mean_power_w"] = watts if avg is None else avg + (watts - avg) / agg["samples"]
            if type(cap) is int and cap > 0:
                frac = power_uw / cap
                agg["cap_ratio_samples"] += 1
                agg["peak_fraction_of_cap"] = max(agg["peak_fraction_of_cap"] or 0.0, frac)
                avg = agg["mean_fraction_of_cap"]
                agg["mean_fraction_of_cap"] = (frac if avg is None else
                    avg + (frac - avg) / agg["cap_ratio_samples"])
        for sensor in ("temp1_input", "temp2_input"):
            reading = sensors.get(sensor) or {}
            value = reading.get("value")
            if reading.get("status") == "supported" and type(value) is int:
                temps = report["peak_temperature_mc_by_sensor"]
                temps[sensor] = max(temps.get(sensor, value), value)
        record = {"elapsed_seconds": round(now - started, 3),
                  "wall_unix_seconds": time.time(), **values}
        file.write(json.dumps(record) + "\n")
        file.flush()

    try:
        with (out / "stress-telemetry.jsonl").open("w", encoding="utf-8") as log:  # noqa: SIM117
            with ThreadPoolExecutor(max_workers=count) as pool:
                pending = {}
                for _ in range(count):
                    name = rotation.popleft()
                    rotation.append(name)
                    fut, info = start_child(pool, name)
                    pending[fut] = info
                sample(log)
                while pending:
                    remaining = deadline - time.monotonic()
                    if not hammer and remaining <= 0 and not deadline_recorded:
                        report["failures"].append("deadline exceeded with active selftest process(es)")
                        deadline_recorded = True
                        stop.set()
                    ready, _ = wait(
                        pending, timeout=0.25 if stop.is_set() else (
                            telemetry_seconds if hammer else min(telemetry_seconds, max(0.0, remaining))),
                        return_when=FIRST_COMPLETED)
                    sample(log)
                    for future in ready:
                        name, seq, launched_at = pending.pop(future)
                        try:
                            output = future.result()
                        except Exception as exc:  # noqa: BLE001 - fail closed and retain the process log
                            output = f"FAIL stress runner exception: {exc!r}\n"
                        (out / f"stress-run-{seq:06d}-{name}.log").write_text(output, encoding="utf-8")
                        report["families"][name]["last_runtime_seconds"] = round(time.monotonic() - launched_at, 3)
                        if hammer:
                            row = specs[name]["hammer"]["row"]
                            observed, errors = parse_hammer(output, row)
                            from lab.radiance.unit_burst import parse_burst_metadata
                            burst_info, burst_errors = parse_burst_metadata(
                                output, row, burst=burst, duty=burst_duty,
                                period_ms=burst_period_ms, coverage=coverage,
                                dma_mib=dma_mib,
                                checks=len(observed["checks"]))
                            if stock and coverage and burst_info.get("fixture_baselines"):
                                prior = stock["families"][name].get("burst_metrics", {}).get(
                                    "fixture_baselines", {})
                                for fixture, digest in burst_info["fixture_baselines"].items():
                                    if prior.get(fixture) != digest:
                                        burst_errors.append(
                                            f"{fixture}: stock={prior.get(fixture)} baseline={digest}")
                                        burst_info["first_fixture_mismatch_seconds"] = 0.0
                                        burst_info.setdefault("stock_mismatches", {})[fixture] = {
                                            "stock": prior.get(fixture), "candidate": digest}
                            report["families"][name]["burst_metrics"] = burst_info
                            errors.extend(burst_errors)
                            hashes = {row: observed["baseline"]} if observed["baseline"] else {}
                        else:
                            hashes, errors = uh.parse_hashes(output)
                            if not hashes:
                                errors.append("no UNITHASH outputs")
                        # An aborted peer after the first failure is not evidence of a separate oracle issue.
                        if errors and not (stop.is_set() and "stress cancelled" in output):
                            report["failures"].append(f"{name} iteration {seq}: " + "; ".join(errors))
                            stop.set()
                        # Preserve valid hammer checks even on nonzero process exit.
                        if not errors or (hammer and hashes):
                            refcases = ({key: value["first_hash"] for key, value in
                                         stock["families"][name]["cases"].items()} if stock else None)
                            mismatches = update_cases(report["families"][name], hashes,
                                                      0.0 if hammer else time.monotonic() - started, refcases)
                            report["iterations"] += 1
                            if hammer:
                                detail = report["families"][name]
                                detail["hammer_metrics"] = observed["done"]
                                first_extra = burst_info.get("first_fixture_mismatch_seconds")
                                if first_extra is not None and row in detail["cases"]:
                                    case = detail["cases"][row]
                                    previous = case.get("first_mismatch_seconds")
                                    case["first_mismatch_seconds"] = (
                                        min(previous, first_extra) if previous is not None
                                        else first_extra)
                                    case["mismatches"] += max(
                                        1, len(burst_info.get("stock_mismatches", {}))
                                        + len(burst_info.get("fixture_failures", [])))
                                for launches, elapsed, digest in observed["checks"]:
                                    mismatches.extend(update_cases(detail, {row: digest},
                                                                   elapsed, refcases))
                                    report["iterations"] += 1
                                if observed["done"] is None:
                                    errors.append(f"{row}: missing completion")
                                elif observed["done"]["failed"]:
                                    errors.append(f"{row}: hammer reported launch or output mismatch")
                                if observed["done"] is not None and observed["done"]["checks"] < 2:
                                    errors.append(f"{row}: fewer than two completed hammer checks")
                                if observed["done"] and not observed["done"]["failed"] and observed["done"]["elapsed_seconds"] + 1e-6 < minutes * 60:
                                    errors.append(f"{row}: hammer ended before requested duration")
                                if errors:
                                    report["failures"].extend(f"{name}: {e}" for e in errors)
                                    stop.set()
                            if mismatches:
                                report["failures"].extend(
                                    f"{name} iteration {seq}: {m}" for m in mismatches)
                                stop.set()
                        save()
                        if not hammer and not stop.is_set() and time.monotonic() < deadline:
                            # Do not start a known-length iteration too late to complete.
                            # All costs are observed from the actual card, not a synthetic timeout.
                            for _ in range(len(rotation)):
                                candidate = rotation.popleft()
                                rotation.append(candidate)
                                observed = report["families"][candidate].get("last_runtime_seconds")
                                if observed is not None and observed >= deadline - time.monotonic():
                                    continue
                                fut, info = start_child(pool, candidate)
                                pending[fut] = info
                                break
                sample(log)
    except BaseException as exc:
        stop.set()
        report["failures"].append("orchestration error: " + repr(exc))
        save()
        raise
    finally:
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        if report["power_state_first"] is None:
            report["failures"].append("no readable initial power control/identity telemetry")
        if not lease.held_by_this_process():
            report["failures"].append("GPU lease lost at completion")
        for name, state in states.items():
            try:
                uh.require_artifacts(state)
            except Exception as exc:  # noqa: BLE001 - fail closed on all digest read failures
                report["failures"].append(f"{name} build artifact changed: {exc}")
        incomplete = [name for name, row in report["families"].items()
                      if not row["cases"] or
                      min(c["iterations"] for c in row["cases"].values()) < 2]
        if incomplete:
            report["failures"].append("fewer than two completed iterations: " + ", ".join(incomplete))
        agg = report["power_sustained_observation"]
        fraction = agg["mean_fraction_of_cap"]
        # No coverage from missing probes: one plausible high reading cannot
        # stand in for a sustained load while later samples are unavailable.
        report["load_qualified"] = bool(
            agg["samples"] >= 2 and agg["samples"] == report["telemetry_samples"] and
            agg["cap_ratio_samples"] == agg["samples"] and
            fraction is not None and fraction >= min_mean_power_fraction)
        report["status"] = "complete"
        report["verdict"] = ("NONPASS" if report["failures"] else
                             "PASS" if report["load_qualified"] else "INSUFFICIENT_LOAD")
        save()
    print(f"stress: {report['verdict']} ({report['iterations']} completed, "
          f"{len(report['failures'])} failures)")
    return report
