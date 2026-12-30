#!/usr/bin/env python3
"""VTP60: native host scheduler gate on a private, attested source snapshot.

The native scheduler fixtures and CMake suite builder own compilation. This
adapter stages only test additions, never edits the shared source/build or
starts an engine. A fresh build is mandatory; ccache may reuse objects.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bigcherry.core import components
from bigcherry.source.identity import SourceAttestation, verify_source_attestation
from bigcherry.hardware.power_receipt import write_json_atomic

FIXTURE = Path(__file__).with_name("scheduler_burst.cpp").resolve()
CASES = ("the_device_fakes_are_the_ones_linked",
         "bc_burst_prompt_boundary_contract",
         "bc_burst_detects_decode_overlap_loss",
         # RSC18, rad0073: only a full pool is pressure for a running request
         "bc_rsc18_a_growth_error_fails_only_its_request_with_that_status",
         "bc_rsc18_a_full_pool_still_evicts_and_preempts",
         # RSC20, rad0073: a device error from any KV growth call harms only the request that asked
         "a_device_error_from_a_step_issued_aheads_kv_growth_harms_no_other_request",
         "a_device_error_from_a_serial_heads_kv_growth_harms_no_other_request",
         "a_device_error_from_a_block_drafters_kv_growth_harms_no_other_request",
         # RSC59, rad0142: the drafter window turns itself on only where it alone would keep it
         "a_drafter_window_is_optional_only_beside_linear_state")
DEFAULT_FIXTURE = FIXTURE.with_name("scheduler_defaults.cpp")
CONFIG_CASES = ("every_listed_option_parses_and_is_reported_as_given",
                "bc_interleave_effective_default", "bc_interleave_effective_exceptions_and_precedence",
                "prefill_interleave_takes_a_step_count_up_to_64",
                "a_retired_flag_is_refused")
# RSC59, rad0142: a stated false emits no flag and must still count as stated
FLEET_CASES = ("a_false_drafter_window_counts_as_stated",)
WAKE_CASES = ("a_returning_waiter_retries_when_a_runner_leaves_cache_blocks",
              "a_declined_restore_that_frees_blocks_retries_once",
              "a_prefilling_neighbour_does_not_retry_the_waiter")
TESTS = tuple("bc_host_" + case for case in CASES + CONFIG_CASES + FLEET_CASES + WAKE_CASES)
KV_CACHE_TESTS = ("bc_kv_cache_contract_test", "bc_kv_cache_trace_test", "bc_kv_conversation_order_test",
                  "bc_kv_cache_replay_test")


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def attestation(source: Path, expected_slice: str) -> SourceAttestation:
    meta = json.loads(source.with_name(source.name + ".metadata.json").read_text())
    if meta["source_slice_id"] != expected_slice:
        raise ValueError("source slice does not match requested candidate")
    a = SourceAttestation(meta["upstream_revision"], meta["source_tree_oid"],
                          meta["git_object_format"], meta["source_slice_id"],
                          frozenset(meta["allowed_untracked"]))
    verify_source_attestation(source, a)
    return a


def tree_files(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): ("link:" + os.readlink(p) if p.is_symlink() else digest(p))
            for p in root.rglob("*") if (p.is_file() or p.is_symlink())
            and ".git" not in p.relative_to(root).parts and "__pycache__" not in p.parts}


def copy_snapshot(source: Path, dest: Path) -> None:
    for p in source.rglob("*"):
        if p.is_symlink() and (Path(os.readlink(p)).is_absolute()
                               or not p.resolve().is_relative_to(source)):
            raise ValueError("external source symlink")
    shutil.copytree(source, dest, symlinks=True, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    if tree_files(source) != tree_files(dest):
        raise ValueError("source snapshot differs")


def extract_interleave_block(text: str) -> str:
    """Extract the real bring-up policy; refuse drift in the integration seam."""
    start = "    if (!cfg_.prefill_interleave_set) {"
    stop = "    /* Control vectors are resolved before any rank declares"
    if text.count(start) != 1 or text.count(stop) != 1:
        raise ValueError("interleave bring-up seam changed; review source")
    lo, hi = text.index(start), text.index(stop)
    block = text[lo:hi].rstrip()
    if hi <= lo or not block.endswith("\n    }"):
        raise ValueError("invalid interleave bring-up block")
    return block + "\n"


def stage_defaults(tree: Path) -> None:
    tests = tree / "tests"
    block = extract_interleave_block((tree / "core/engine_bringup.cpp").read_text())
    (tests / "bc_interleave_default.inc").write_text(block)
    shutil.copyfile(DEFAULT_FIXTURE, tests / "bc_scheduler_default_cases.h")
    with (tests / "config_test.cpp").open("a") as f:
        f.write('\n#include "bc_scheduler_default_cases.h"\n')


def stage_fixture(tree: Path) -> None:
    tests = tree / "tests"
    native = tests / "sched_test.cpp"
    cmake = tests / "CMakeLists.txt"
    text = FIXTURE.read_text()
    include = '#include "sched_test.cpp"'
    if text.count(include) != 1 or "bc_burst_prompt_boundary_contract" in native.read_text():
        raise ValueError("ambiguous fixture insertion")
    header = tests / "bc_scheduler_burst_cases.h"
    if header.exists():
        raise ValueError("test fixture already staged")
    # Real KVManager pulls dispatch.cpp into the link, overriding every weak
    # scheduler device fake. Share the native Fixture, but link the real-cache
    # cases separately and require their results in the same CTest receipt.
    source = native.read_text()
    wake = '#include "tests/admission_wake.inc"'
    fixture, marker, _ = source.partition("\nTEST(")
    if (source.count(wake) != 1 or not marker or "struct Fixture" not in fixture
            or wake in fixture):
        raise ValueError("unexpected native scheduler fixture or admission wake include")
    (tests / "bc_wake_cases.cpp").write_text(
        "#define SCHED_FAKES_KV_ONLY 1\n" + fixture + "\n" + wake + "\n")
    native.write_text(source.replace(wake, ""))
    with cmake.open("a") as f:
        f.write("\nrad_add_test_suite(rad_suite_bc_wake TESTS bc_wake_cases)\n")
    header.write_text(text.replace(include, "", 1))
    with native.open("a") as f:
        f.write('\n#include "bc_scheduler_burst_cases.h"\n')
    stage_defaults(tree)
    register_cases(cmake, "sched_test", CASES)
    register_cases(cmake, "config_test", CONFIG_CASES)
    register_cases(cmake, "fleet_config_test", FLEET_CASES)
    register_cases(cmake, "bc_wake_cases", WAKE_CASES)


# Radiance 2.8.0 groups the native tests into one runner binary per domain; a test file is a suite of it, chosen with
# `--suite <file>`, and a case is selected by name pattern.
SUITE_BINARY = {"bc_wake_cases": "rad_suite_bc_wake", "sched_test": "rad_suite_sched", "config_test": "rad_suite_core", "fleet_config_test": "rad_suite_core"}


def register_cases(cmake: Path, target: str, cases: tuple[str, ...]) -> None:
    binary = SUITE_BINARY[target]
    with cmake.open("a") as f:
        for case in cases:
            name = "bc_host_" + case
            f.write(f'\nadd_test(NAME {name} COMMAND {binary} --suite {target} {case})\n')
            f.write(f'set_tests_properties({name} PROPERTIES LABELS "unit;fast;bc_host" '
                    'TIMEOUT 60 ENVIRONMENT "${RAD_TEST_ENV}")\n')


def validate_results(path: Path) -> None:
    cases = list(ET.parse(path).iter("testcase"))
    if sorted(c.attrib.get("name") for c in cases) != sorted(TESTS):
        raise ValueError("missing, duplicate or unexpected native test")
    for case in cases:
        name = case.attrib["name"]
        output = case.findtext("system-out", "")
        expected = name.removeprefix("bc_host_")
        if (case.find("failure") is not None or case.find("error") is not None
                or case.find("skipped") is not None or case.attrib.get("status") == "notrun"
                or "FAIL " in output or "SKIP " in output
                or not any(line.strip() == "ok   " + expected for line in output.splitlines())):
            raise ValueError(f"native test did not prove pass: {name}")


def failed_checks(text: str, limit: int = 40) -> list[str]:
    """Each failed case of a native suite with the check that failed it: the log's tail does not name them."""
    lines = text.splitlines()
    out = [row for i, line in enumerate(lines) if line.startswith("  FAIL ") for row in lines[i:i + 3]]
    return out[:limit]


def validate_memory_suite(log: Path) -> None:
    """ctest passed; a suite that skipped itself (exit 77) is not a run."""
    text = log.read_text()
    if "100% tests passed" not in text or "***Skipped" in text or "***Not Run" in text:
        raise ValueError("the native memory suite did not run")


def validate_kv_cache_tests(log: Path) -> None:
    """Every named test ran and passed."""
    text = log.read_text()
    missing = [name for name in KV_CACHE_TESTS if not re.search(rf"{name} \.+ +Passed", text)]
    if missing or "100% tests passed" not in text:
        raise ValueError("host KV cache tests did not all run and pass: " + ", ".join(missing or KV_CACHE_TESTS))


def run_logged(command, log: Path, env: dict) -> float:
    print("+", " ".join(map(str, command)), flush=True)
    start = time.monotonic()
    with log.open("w") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                       env=env, check=True)
    return time.monotonic() - start


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--expected-slice", required=True)
    ap.add_argument("--component-repo", type=Path, required=True)
    ap.add_argument("--expected-component-sha256", help="independently expected serving component digest")
    ap.add_argument("--output", type=Path, required=True, help="new local run directory")
    ap.add_argument("--native-sim", action="store_true", help="stage native simulator extension")
    ap.add_argument("--cc", default="gcc-14")
    ap.add_argument("--cxx", default="g++-14")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--prefix-path", default="")
    args = ap.parse_args()
    os.nice(19)
    if args.jobs < 1:
        ap.error("jobs must be positive")
    source = args.source.resolve(strict=True)
    root = args.output.resolve()
    if root.is_relative_to(source) or root.is_relative_to(args.component_repo.resolve()):
        ap.error("output must be outside input trees")
    a = attestation(source, args.expected_slice)
    component = args.component_repo.resolve(strict=True) / "engines/radiance/components/serving"
    before = components.load(component, "radiance").content_digest()
    if args.expected_component_sha256 is not None and before != args.expected_component_sha256:
        raise ValueError("serving component does not match expected digest")
    component_revision = subprocess.check_output(["git", "-C", str(args.component_repo), "rev-parse", "HEAD"], text=True).strip()
    root.mkdir(parents=True, exist_ok=False)
    tree, build = root / "src", root / "build"
    serving = root / "component/engines/radiance/components/serving"
    copy_snapshot(source, tree)
    copy_snapshot(component, serving)
    for directory in ("layouts/radiance", "docs/design/serving-manifest-v2"):
        copy_snapshot(args.component_repo.resolve(strict=True) / directory, root / "component" / directory)
    # RSC30: the cache methods are a component too (rad0082 requires -DBC_KV_CACHE_CMAKE), copied beside the serving one.
    kv_cache = root / "component/engines/radiance/components/kv-cache"
    copy_snapshot(args.component_repo.resolve(strict=True) / "engines/radiance/components/kv-cache", kv_cache)
    # The prefill governor policy is a component too (rad0036 requires -DBC_SCHEDULING_CMAKE), copied beside the others.
    scheduling = root / "component/engines/radiance/components/scheduling"
    copy_snapshot(args.component_repo.resolve(strict=True) / "engines/radiance/components/scheduling", scheduling)
    # rad0002's engine headers and admission source belong to the same snapshot.
    remote = serving.parent / "moe-remote"
    copy_snapshot(component.parent / "moe-remote", remote)
    if components.load(serving, "radiance").content_digest() != before:
        raise ValueError("component snapshot differs")
    # Recheck the live source once copied; do not build against a moving cache.
    verify_source_attestation(source, a)
    stage_fixture(tree)
    if args.native_sim:
        from scheduler_sim import stage_sim
        stage_sim(tree)
    env = dict(os.environ, ROCR_VISIBLE_DEVICES="99", HIP_VISIBLE_DEVICES="",
               OMP_WAIT_POLICY="PASSIVE", OMP_NUM_THREADS="4", RAD_TEST_STRICT="1")
    for key in ("RAD_TEST_FILTER", "RAD_SCHED_SIM", "RAD_TEST_LEVEL"):
        env.pop(key, None)
    configure = ["cmake", "-S", str(tree), "-B", str(build), "-G", "Ninja",
                 "-DCMAKE_BUILD_TYPE=Release", "-DRAD_WITH_HIP=OFF",
                 "-DRAD_BUILD_TESTS=ON", "-DRAD_WITH_FFMPEG=ON",
                 f"-DCMAKE_C_COMPILER={args.cc}", f"-DCMAKE_CXX_COMPILER={args.cxx}",
                 "-DCMAKE_C_COMPILER_LAUNCHER=ccache", "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache",
                 f"-DCMAKE_PROJECT_radiance_INCLUDE={remote / 'native_build.cmake'}",
                 f"-DBC_SERVING_V2_CMAKE={serving / 'bc_serving_v2.cmake'}",
                 f"-DBC_KV_CACHE_CMAKE={kv_cache / 'CMakeLists.txt'}",
                 f"-DBC_SCHEDULING_CMAKE={scheduling / 'CMakeLists.txt'}",
                 f"-DCMAKE_PREFIX_PATH={args.prefix_path}"]
    receipt = {"kind": "native-host-scheduler-screen", "source_slice_id": a.source_slice_id,
               "source_tree_oid": a.tree_oid, "source_revision": a.upstream_revision,
               "fixture_sha256": digest(FIXTURE), "default_fixture_sha256": digest(DEFAULT_FIXTURE),
               "interleave_block_sha256": digest(tree / "tests/bc_interleave_default.inc"), "serving_component_sha256": before,
               "component_repo_revision": component_revision,
               "tests": list(TESTS), "status": "failed",
               "native_sim": args.native_sim,
               "staged_wake_test_sha256": digest(tree / "tests/bc_wake_cases.cpp"),
               "staged_scheduler_test_sha256": digest(tree / "tests/sched_test.cpp")}
    try:
        receipt["configure_s"] = run_logged(configure, root / "configure.log", env)
        receipt["build_s"] = run_logged(["cmake", "--build", str(build), "--target",
                                         "rad_suite_sched", "rad_suite_bc_wake", "rad_suite_core", "bc_native_fleet_config_test", "--parallel", str(args.jobs)],
                                        root / "build.log", env)
        receipt["fleet_config_s"] = run_logged(["ctest", "--test-dir", str(build), "-R", "^bc_native_fleet_config_test$",
                                                "--no-tests=error", "--output-on-failure"], root / "fleet-config.log", env)
        receipt["test_s"] = run_logged(["ctest", "--test-dir", str(build), "-L", "^bc_host$",
                                        "--no-tests=error", "--output-on-failure",
                                        "--test-output-size-passed", "1048576",
                                        "--output-junit", str(root / "tests.xml")],
                                       root / "test.log", env)
        validate_results(root / "tests.xml")
        # The whole upstream memory suite (prefix cache, host tier, tier verify): the patches change what it covers.
        receipt["memory_build_s"] = run_logged(["cmake", "--build", str(build), "--target", "mem_test",
                                                "radtest_rows", "--parallel", str(args.jobs)],
                                               root / "memory-build.log", env)
        try:
            receipt["memory_test_s"] = run_logged(["ctest", "--test-dir", str(build), "-R", "^mem_test$",
                                                   "--no-tests=error", "--output-on-failure"],
                                                  root / "memory-test.log", env)
        except subprocess.CalledProcessError:
            print("\n".join(failed_checks((root / "memory-test.log").read_text(errors="replace"))), flush=True)
            raise
        validate_memory_suite(root / "memory-test.log")
        # The host KV tier's cache methods (components/kv-cache).
        receipt["kv_cache_build_s"] = run_logged(["cmake", "--build", str(build), "--target", *KV_CACHE_TESTS,
                                                  "--parallel", str(args.jobs)], root / "kv-cache-build.log", env)
        try:
            receipt["kv_cache_test_s"] = run_logged(["ctest", "--test-dir", str(build), "-R",
                                                     "^(" + "|".join(KV_CACHE_TESTS) + ")$", "--no-tests=error",
                                                     "--output-on-failure"], root / "kv-cache-test.log", env)
        except subprocess.CalledProcessError:
            print("\n".join(line for line in (root / "kv-cache-test.log").read_text(errors="replace").splitlines()
                            if line.startswith("FAIL")), flush=True)
            raise
        validate_kv_cache_tests(root / "kv-cache-test.log")
        receipt["test_binary_sha256"] = digest(build / "tests/rad_suite_sched")
        receipt["config_binary_sha256"] = digest(build / "tests/rad_suite_core")
        receipt["core_archive_sha256"] = digest(build / "core/librad_core.a")
        receipt["junit_sha256"] = digest(root / "tests.xml")
        receipt["status"] = "passed"
    finally:
        write_json_atomic(root / "result.json", receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
