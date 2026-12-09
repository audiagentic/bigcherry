#!/usr/bin/env python3
"""gfx1100 plugin A/B (KAB08): build the whole libr3d-bc plugin from a patched tree, check it against a reference build.

  bc_plugin_ab.py build   --reference-build DIR [--patch ID ...] [--tree DIR] [--kernels REGEX] [--out DIR]
  bc_plugin_ab.py measure OUT --bdf BDF --op NAME [--op NAME ...]        (holds the card: run under the gpu lease)
  bc_plugin_ab.py run     --reference-build DIR --bdf BDF --op NAME ...   (build, then measure under the gpu lease)

The reference is a build directory of the lane (it carries bin/rad-kbench, radiance_home with the shipped
libr3d-bc.so and the recorded fixture kernels.rkb); installed releases carry no rad-kbench. The candidate is the
libr3d-bc component built from the composed source through its own CMake, so there is no unit subset: the plugin is the
unit, and what changed is read from the two plugin ELFs.

  resources  per-kernel VGPR / SGPR / spill / private / LDS / workgroup records and the kernel code, reference against
             candidate, scoped by --kernels (no card);
  replay     rad-kbench through kbench_ab.py on both sides for the named ops: per case, the correctness verdict and its
             margin against the recorded answer, and the device time. Output is identical only where both sides'
             verdict is ok and their margins are equal; an op with no case on either side is unproven, never passed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(HERE))

import unit_harness as uh  # noqa: E402  (compose, prefix, cmake, ELF resource records)

ARCH = "gfx1100"
PLUGIN = "libr3d-bc.so"
COMPONENT = ROOT / "engines" / "radiance" / "components" / "libr3d-bc"
# The libraries a gfx1100 serving run loads, first wins: the plugin under test first, then what it falls back to.
FALLBACK = ("libr3d", "libgeneric_gfx11")


class AbError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def reference_parts(build: Path) -> dict:
    """The pieces of a lane build the A/B needs; each must exist."""
    parts = {"home": build / "radiance_home", "binary": build / "bin" / "rad-kbench"}
    parts["plugin"] = parts["home"] / "kernels" / PLUGIN
    parts["fixture"] = parts["home"] / "kernels.rkb"
    for name, path in parts.items():
        if not path.exists():
            raise AbError(f"reference build lacks {name}: {path}")
    return parts


def stage_build(args) -> Path:
    ref = reference_parts(Path(args.reference_build).resolve(strict=True))
    out = Path(args.out) if args.out else uh.work_root() / "unit-harness" / f"bc-plugin-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}"
    if any((out / f).exists() for f in ("build.json", "kbench", "src")):
        raise AbError("output already holds a build; select a new --out")
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    tree = uh.compose(args.patch or [], Path(args.tree) if args.tree else None, out, args.without or [])
    uh.write_prefix(tree, ARCH, out / "prefix")
    build = out / "build"
    uh.cmake_build(COMPONENT, build, ["-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_PREFIX_PATH={out / 'prefix'}",
                                      f"-DRADIANCE_SRC={tree}"], ["libr3d-bc"], out / "build.log")
    found = sorted(build.rglob(PLUGIN))
    if not found:
        raise AbError(f"{PLUGIN} was not built; see {out / 'build.log'}")
    plugin = found[0]
    pattern = re.compile(args.kernels) if args.kernels else None
    ref_records, cand_records = uh.kernel_records(ref["plugin"], ARCH), uh.kernel_records(plugin, ARCH)
    diff = uh.diff_records(ref_records, cand_records, pattern)
    changed = uh.code_changed(uh.kernel_code(ref["plugin"], ARCH), uh.kernel_code(plugin, ARCH), pattern)
    state = {"arch": ARCH, "plugin": str(plugin), "plugin_sha256": sha256(plugin), "tree": str(tree),
             "reference_build": str(Path(args.reference_build).resolve()), "reference_plugin_sha256": sha256(ref["plugin"]),
             "resources": diff, "code_changed": changed, "build_seconds": round(time.monotonic() - started, 1)}
    (out / "build.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    print(f"built {PLUGIN} in {state['build_seconds']:.0f} s: {plugin}")
    print(uh.resource_summary(diff, cand_records))
    print(f"code: {len(changed)} kernel(s) differ from the reference" + ("" if changed else "; no replay needed"))
    return out


def candidate_home(out: Path, ref: dict, plugin: Path) -> Path:
    """A radiance home that is the reference's, except libr3d-bc.so: everything else is a link, nothing is copied."""
    home = out / "home-cand"
    if home.exists():
        raise AbError(f"{home} exists")
    for sub in ("kernels", "bin"):
        (home / sub).mkdir(parents=True)
    for entry in ref["home"].iterdir():
        if entry.name not in ("kernels", "bin"):
            (home / entry.name).symlink_to(entry)
    for entry in (ref["home"] / "kernels").iterdir():
        (home / "kernels" / entry.name).symlink_to(plugin if entry.name == PLUGIN else entry)
    (home / "bin" / "rad-kbench").symlink_to(ref["binary"])
    return home


def libraries() -> list[str]:
    return [PLUGIN[:-3], *FALLBACK]


def classify(comparison: dict, ops: list[str]) -> dict:
    """Per requested op: identical / differs / unproven. Unproven means no matched case, never a pass."""
    result = {}
    for op in ops:
        cases = [c for c in comparison["cases"] if c["op"] == op or c["op"].startswith(op)]
        unmatched = [c for c in comparison["only_a"] + comparison["only_b"] if c["op"] == op or c["op"].startswith(op)]
        if not cases:
            result[op] = {"status": "unproven", "cases": 0, "unmatched": len(unmatched)}
            continue
        same = all(c["a_verdict"] == c["b_verdict"] == "ok" and c["a_margin"] == c["b_margin"] for c in cases)
        ratios = [c["ratio_b_over_a"] for c in cases if c["ratio_b_over_a"] is not None]
        result[op] = {"status": "identical" if same and not unmatched else "differs" if not same else "partial",
                      "cases": len(cases), "unmatched": len(unmatched),
                      "worst_ratio": max(ratios) if ratios else None, "best_ratio": min(ratios) if ratios else None}
    return result


def stage_measure(out: Path, *, bdf: str, ops: list[str], timeout_s: float = 1800) -> dict:
    state = json.loads((out / "build.json").read_text(encoding="utf-8"))
    ref = reference_parts(Path(state["reference_build"]))
    plugin = Path(state["plugin"])
    if sha256(plugin) != state["plugin_sha256"]:
        raise AbError("the built plugin changed since build")
    if (out / "kbench").exists():
        raise AbError("measurement already exists; use a new build output")
    device = uh.device_index(ARCH, bdf)
    home = candidate_home(out, ref, plugin)
    sides = {"a": {"name": "reference", "build_dir": state["reference_build"], "kernels": libraries()},
             "b": {"name": "candidate", "radiance_home": str(home), "kernels": libraries()}}
    (out / "sides.json").write_text(json.dumps(sides, indent=2) + "\n", encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "tools")}
    ab = [sys.executable, str(HERE / "kbench_ab.py")]
    run = [*ab, "run", "--sides", str(out / "sides.json"), "--fixture", str(ref["fixture"]), "--out", str(out / "kbench"),
           "--device", device, "--timeout-s", str(timeout_s)] + [x for op in ops for x in ("--op", op)]
    done = subprocess.run(run, env=env, check=False)
    if done.returncode:
        raise AbError(f"kbench_ab run exited {done.returncode}")
    compare = [*ab, "compare", str(out / "kbench" / "reference"), str(out / "kbench" / "candidate"), "--out", str(out / "compare"),
               *[x for op in ops for x in ("--expected-op", op)]]
    done = subprocess.run(compare, env=env, check=False)
    if done.returncode:
        raise AbError(f"kbench_ab compare exited {done.returncode}")
    comparison = json.loads((out / "compare.json").read_text(encoding="utf-8"))
    result = {"bdf": bdf, "ops": classify(comparison, ops), "plugin_sha256": state["plugin_sha256"]}
    (out / "measure.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for op, r in result["ops"].items():
        print(f"{op}: {r['status']} ({r['cases']} case(s), {r['unmatched']} unmatched"
              + (f", ratio {r['best_ratio']:.3f}..{r['worst_ratio']:.3f}" if r.get("worst_ratio") else "") + ")")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def build_args(sp):
        sp.add_argument("--reference-build", required=True, help="a lane build directory with rad-kbench, radiance_home and kernels.rkb")
        sp.add_argument("--patch", action="append", help="a patch id added to the production composition")
        sp.add_argument("--without", action="append", help="a production patch id left out of the composition")
        sp.add_argument("--tree", help="an already composed source tree instead of the production composition")
        sp.add_argument("--kernels", help="regular expression scoping the resource and code comparison")
        sp.add_argument("--out", help="output folder (default: under the work root)")

    build_args(commands.add_parser("build", help="build the plugin and compare resource records (no card)"))
    measure = commands.add_parser("measure", help="kbench replay on both sides (holds the card: run under the gpu lease)")
    measure.add_argument("out")
    measure.add_argument("--bdf", required=True)
    measure.add_argument("--op", action="append", required=True)
    measure.add_argument("--timeout-s", type=float, default=1800)
    run = commands.add_parser("run", help="build, then measure under the gpu lease")
    build_args(run)
    run.add_argument("--bdf", required=True)
    run.add_argument("--op", action="append", required=True)
    run.add_argument("--ttl", default="40m", help="gpu lease ttl, one unit")
    run.add_argument("--est", default="15m")
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            stage_build(args)
            return 0
        if args.command == "measure":
            result = stage_measure(Path(args.out), bdf=args.bdf, ops=args.op, timeout_s=args.timeout_s)
            return 0 if all(r["status"] == "identical" for r in result["ops"].values()) else 1
        out = stage_build(args)
        command = [sys.executable, str(Path(__file__).resolve()), "measure", str(out), "--bdf", args.bdf] + [x for op in args.op for x in ("--op", op)]
        lease = ["agent-lease", "acquire", "gpu", "--ttl", args.ttl, "--est", args.est, "--wait",
                 "--purpose", "bc plugin A/B gfx1100", "--", *command]
        return subprocess.run(lease, check=False).returncode
    except (AbError, uh.HarnessError, OSError, ValueError, KeyError) as error:
        print(f"bc_plugin_ab: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
