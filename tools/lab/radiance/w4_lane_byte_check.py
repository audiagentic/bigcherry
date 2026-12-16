#!/usr/bin/env python3
"""Helper output bytes of two builds on the same real requests (RUM26 N4: private W4 lanes against the engine's block).

    w4_lane_byte_check.py BUILD_A BUILD_B LAYOUT.yaml OUT [--set PATH=VALUE ...] [--every N] [--max N]

Serves LAYOUT on BUILD_B with the pre-queue off, so small and large lane requests both pass the loop that captures them,
and keeps every Nth of each helper's requests (at most --max). Then replays each helper's captures on that helper's card
with both builds' worker and kernels and compares the hash of the result bytes, request by request. The pre-queue and the
combine are not replayed. Needs the layout's cards to itself (call it under the host's lease) and BC_MODEL_ROOT.
OUT must not exist and holds several GiB of captures.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import socket
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import arm_yaml  # noqa: E402
from two_build_check import LONG, PROMPTS  # noqa: E402
from bigcherry.bench import served_run  # noqa: E402
from bigcherry.bench.reuse import completion, corpus_ids, get_text  # noqa: E402

HEADER = struct.Struct("<9I")   # CaptureHeader (worker_harness.h): magic, version, layer, rows, route_count, hidden, experts, ...
ROUTE = struct.Struct("<HHf")   # Route (moe_remote_shm.h): token and slot, expert, weight


@dataclass(frozen=True)
class CaptureArm(served_run.Arm):
    experiment: Path = Path()

    def command(self, run_dir: Path) -> list[str]:
        return [*super().command(run_dir), "--lab-experiment", str(self.experiment)]


def capture(args) -> Path:
    """Serve BUILD_B once; returns the run manifest, the captures are in OUT/captures."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    folder, captures = args.out / "serve", args.out / "captures"
    folder.mkdir()
    captures.mkdir()
    experiment = args.out / "capture.json"
    experiment.write_text(json.dumps({"diagnostics": {"lanes": {
        "capture_file": str(captures), "capture_every": args.every, "capture_max": args.max}}}))
    native = folder / f"{args.layout.stem}.yaml"
    arm_yaml.write_arm(args.layout, native, [*args.set, "x-bigcherry.handoff.prequeue=off",
                                             "x-bigcherry.power.profile=stock", f"server.port={port}"])
    arm = CaptureArm(build=args.build_b, config=native.stem, native_config=native, configs=folder,
                     model_root=Path(os.environ["BC_MODEL_ROOT"]), work_root=args.out / "work", experiment=experiment)
    with served_run.served(arm, folder, start_timeout_s=args.start_timeout) as (url, manifest):
        model = json.loads(get_text(url, "/v1/models"))["data"][0]["id"]
        completion(url, model, corpus_ids(url, model, LONG, 1), 1, 1800)
        for prompt in PROMPTS:
            completion(url, model, corpus_ids(url, model, prompt, 1), 48, 1800)
        kept = args.out / "run-manifest.json"
        kept.write_text(manifest.read_text(encoding="utf-8"), encoding="utf-8")
    return kept


def rehome(manifest: Path, build: Path, dest: Path) -> None:
    """The run manifest with its kernels taken from BUILD, digests recomputed as the loader asks."""
    doc = json.loads(manifest.read_text(encoding="utf-8"))

    def walk(node):
        items = node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else ()
        for key, value in items:
            if key == "radiance_home" and isinstance(value, str):
                node[key] = str(build / "radiance_home")
            else:
                walk(value)

    walk(doc)
    experiment = doc["spec"].setdefault("experiment", {})
    experiment["diagnostics"] = {"kernels": {"sweep_fast": True}}   # hashes only, no CPU reference
    doc["spec"]["intent"]["service"]["profile"] = "lab"   # spec.experiment is refused under production
    doc["provenance"]["/spec/experiment"] = dict(doc["provenance"]["/spec/handoff/kernels"],
                                                 **{"class": "diagnostic", "origin": "detected", "source": Path(__file__).name})
    dest.write_text(json.dumps(doc))
    for _ in range(4):
        run = subprocess.run([str(build / "radiance_home/bin/bc-serve"), "helper-exec", str(dest), "helper0", "--",
                              "/bin/true"], capture_output=True, text=True)
        if run.returncode == 0:
            return
        found = (re.search(r"recorded (sha256:[0-9a-f]+), computed (sha256:[0-9a-f]+)", run.stderr)
                 or re.search(r"cache_key (\S+) is not this configuration's (\S+)", run.stderr))
        if not found:
            break
        dest.write_text(dest.read_text().replace(found.group(1), found.group(2)))
    raise SystemExit(f"{dest}: {build} refuses the manifest:\n{run.stderr}")


def by_helper(manifest: Path, captures: Path) -> dict[str, list[tuple[Path, int, int]]]:
    """role -> (file, layer, rows), from the run's owner map: a capture's experts are all one helper's."""
    spec = json.loads(manifest.read_text(encoding="utf-8"))["spec"]
    roles = [h["role"] for h in spec["processes"]["helpers"]]
    owner = {(layer, expert): role for role, held in zip(roles, spec["plan"]["owner_map"]["helpers"])
             for layer, expert in held["experts"]}
    out = collections.defaultdict(list)
    for path in sorted(captures.glob("req-*.bin")):
        data = path.read_bytes()
        _, _, layer, rows, routes, _, experts = HEADER.unpack_from(data)[:7]
        base = HEADER.size + 4 * experts
        held = {owner.get((layer, ROUTE.unpack_from(data, base + ROUTE.size * i)[1])) for i in range(routes)}
        if len(held) != 1 or None in held:
            raise SystemExit(f"{path}: its experts are not one helper's ({sorted(map(str, held))})")
        out[held.pop()].append((path, layer, rows))
    return out


def replay(build: Path, manifest: Path, role: str, model: Path, files: list[Path], log: Path) -> list[str]:
    run = subprocess.run([str(build / "radiance_home/bin/bc-serve"), "helper-exec", str(manifest), role, "--",
                          str(build / "radiance_home/helpers/r3_moe_worker"), "--replay-sweep", str(model),
                          *map(str, files)], capture_output=True, text=True, timeout=3600)
    log.write_text(run.stdout + run.stderr)
    hashes = re.findall(r"^replay_hash .* fnv64=([0-9a-f]+)$", run.stdout, re.M)
    if len(hashes) != len(files):
        raise SystemExit(f"{role}: {len(hashes)} of {len(files)} captures replayed (exit {run.returncode}); see {log}")
    return hashes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("build_a", type=Path)
    ap.add_argument("build_b", type=Path)
    ap.add_argument("layout", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--set", action="append", default=[], help="an arm_yaml.py edit for the capture run")
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--max", type=int, default=400)
    ap.add_argument("--start-timeout", type=float, default=900.0)
    args = ap.parse_args()
    args.build_a, args.build_b = args.build_a.resolve(), args.build_b.resolve()
    args.layout, args.out = args.layout.resolve(), args.out.resolve()
    args.out.mkdir()
    manifest = capture(args)
    groups = by_helper(manifest, args.out / "captures")
    if not groups:
        raise SystemExit("the run captured nothing")
    spec = json.loads(manifest.read_text(encoding="utf-8"))["spec"]
    model = Path(spec["intent"]["model"])
    builds = {"a": args.build_a, "b": args.build_b}
    for side, build in builds.items():
        rehome(manifest, build, args.out / f"manifest-{side}.json")
    differ = 0
    for role, held in sorted(groups.items()):
        files = [path for path, _, _ in held]
        a, b = (replay(builds[s], args.out / f"manifest-{s}.json", role, model, files, args.out / f"replay-{role}-{s}.log")
                for s in ("a", "b"))
        for label, rows_in in (("small", lambda r: r <= 64), ("large", lambda r: r > 64)):
            mine = [i for i, (_, _, rows) in enumerate(held) if rows_in(rows)]
            bad = [i for i in mine if a[i] != b[i]]
            differ += len(bad)
            first = ""
            if bad:
                path, layer, rows = held[bad[0]]
                first = f"; first {path.name} layer {layer} rows {rows}"
            print(f"{role} {label}: {len(mine)} requests, {len(bad)} differ{first}")
    print("PASS" if not differ else "FAIL")
    return 1 if differ else 0


if __name__ == "__main__":
    raise SystemExit(main())
