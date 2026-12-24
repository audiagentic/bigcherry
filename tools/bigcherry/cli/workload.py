"""Workload commands. `run` sends traffic to an already-running server; `measure` takes the GPU lease, starts the arm
with the build's bc-serve, runs, and stops. Both publish one run record unless --no-record."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import uuid
from pathlib import Path

from .. import serving_layouts
from ..bench import reuse, served_run, workloads
from ..core import paths
from ..core.context import resolve_work_root

# The exit code of a run that was measured and recorded but does not measure what it claims.
INVALID = 3


def _run_folder(args: argparse.Namespace) -> Path:
    return args.runs_root / f"{workloads.timestamp()[:10]}-{args.id}-{uuid.uuid4().hex[:8]}"


def measure(args: argparse.Namespace, cfg: dict, url: str, manifest: Path | None, run: Path,
            session_dir: Path | None = None) -> int:
    """Run the workload against the server at `url`, keep the result in `run` and publish its record. `session_dir`
    holds the owner session that started the server, where it is not beside the manifest (a reused stored plan's
    manifest lives in bc-serve's store)."""
    # Pin native manifest content while it exists. Historical paths alone
    # cannot reconstitute deleted manifests from the 2026-11-17 purge.
    info = workloads.live_info(url, manifest)
    manifest_bytes = host_start = None
    if args.record:
        if not info.get("manifest"):
            raise workloads.WorkloadError("verified live manifest required for v1 measurement (or --no-record)")
        manifest_bytes = Path(info["manifest"]).read_bytes()
        # Verify the native owner's SHA-sealed start receipt before the first request.
        host_start = workloads.host_facts.read_owner_start(session_dir or Path(info["manifest"]).parent)
    before = workloads.host_facts.power_state()
    extra: dict = {"fixture": args.fixture}
    metrics, details = workloads.execute(args.id, url, args.repo_root, cfg, args.power_sample_seconds, extra)
    after = workloads.host_facts.power_state()
    invalid = extra.get("invalid") or []
    details["power_state_changed_during_run"] = before != after
    details["runner_commit"] = workloads.git_head(args.repo_root)
    details["workload_config"] = cfg
    details["url"] = url
    if invalid:
        details["invalid"] = invalid
    run.mkdir(parents=True, exist_ok=True)
    row = workloads.make_row(args.id, cfg, metrics, details, info, run_folder=str(run), power=before)
    (run / "result.json").write_text(json.dumps(row, indent=1) + "\n")
    digest = None
    if args.record:
        env_keys = ("ROCM_PATH", "HIP_PATH", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
        digest = workloads.publish_record(
            row, manifest_bytes=manifest_bytes, work_root=args.work_root,
            argv=list(sys.argv),
            environment={name: os.environ[name] for name in env_keys if name in os.environ},
            host_snapshot=host_start, extra_inputs=extra.get("inputs"), invalid=invalid or None,
            session_dir=session_dir,
        )
        (run / "record.sha256").write_text(digest + "\n")
    print(f"{args.id}@{cfg['version']} {row['row_id']} -> {run}")
    for name, metric in metrics.items():
        if name == "run_board_watts":
            cards = ", ".join(f"{bdf} {w:.0f}" for bdf, w in metric["median"].items())
            print(f"  board watts (median over the run): {metric['total_median']:.0f} W total ({cards})")
        elif name != "board_watts":
            print(f"  {name}: {metric['median']:.3f} {metric['unit']}")
    print(f"run-record v1: {digest}" if digest else "not recorded (--no-record)")
    if invalid:
        print(f"INVALID RUN: {', '.join(invalid)}", file=sys.stderr)
        return INVALID
    return 0


def _make_fixture(args: argparse.Namespace, cfg: dict) -> int:
    if cfg["kind"] != "reuse":
        raise workloads.WorkloadError(f"{args.id} takes no fixture")
    if args.out.exists():
        raise workloads.WorkloadError(f"refusing to replace the fixture {args.out}")
    text, corpus_sha = workloads.doc_blob(args.repo_root)
    fixture = reuse.make_fixture(args.url, cfg, text, progress=lambda line: print(line, flush=True))
    fixture.update(corpus_sha256=corpus_sha, runner_commit=workloads.git_head(args.repo_root))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(fixture, separators=(",", ":")) + "\n")
    print(f"fixture {args.out}")
    return 0


def _measure_served(args: argparse.Namespace, cfg: dict) -> int:
    code = served_run.run_under_lease(args.lease, args.ttl, f"workload measure {args.id}", args.wait, sys.argv[1:])
    if code is not None:
        return code
    arm = served_run.Arm(
        build=args.build.resolve(), config=args.config, native_config=args.native_config.resolve(),
        configs=(args.configs or serving_layouts.layout_path(args.repo_root, args.config).parent).resolve(),
        model_root=args.model_root.resolve(), work_root=(args.serve_work_root or args.work_root).resolve(),
        allow_power_apply=args.allow_power_apply)
    run = _run_folder(args).resolve()
    if args.power_profile != "default":
        arm = dataclasses.replace(arm, native_config=served_run.pin_power_profile(
            arm.native_config, args.power_profile, run / "native-config.yaml"))
    with served_run.served(arm, run, start_timeout_s=args.start_timeout) as (url, manifest):
        return measure(args, cfg, url, manifest, run, session_dir=run / served_run.RUN_SUBDIR)


def cmd_workload(args: argparse.Namespace) -> int:
    try:
        specs = workloads.catalog()
        if args.workload_action == "list":
            for key, cfg in specs.items():
                print(f"{key}@{cfg['version']:<3} {cfg['description']}")
            return 0
        cfg = specs.get(args.id)
        if cfg is None:
            raise workloads.WorkloadError(f"unknown workload {args.id!r}")
        if args.workload_action == "fixture":
            return _make_fixture(args, cfg)
        # Refused before any lease is taken or server started.
        if cfg["kind"] == "reuse" and not (args.fixture and args.fixture.is_file()):
            raise workloads.WorkloadError("a reuse workload needs --fixture FILE (made by `workload fixture`)")
        if args.workload_action == "measure":
            return _measure_served(args, cfg)
        if args.manifest and not args.manifest.is_file():
            raise workloads.WorkloadError(f"manifest does not exist: {args.manifest}")
        return measure(args, cfg, args.url, args.manifest, _run_folder(args))
    except (ValueError, OSError, KeyError) as exc:
        print(f"workload: {exc}", file=sys.stderr)
        return 2


def register(sub) -> None:
    parser = sub.add_parser("workload", help="versioned inference workloads, measured into run records")
    actions = parser.add_subparsers(dest="workload_action", required=True)
    actions.add_parser("list", help="list canonical workload ids and versions").set_defaults(func=cmd_workload)
    root = paths.REPO_ROOT

    fixture = actions.add_parser(
        "fixture", help="reuse workloads: freeze the prompts and one reference generation of the replies")
    fixture.add_argument("id")
    fixture.add_argument("--url", required=True, help="the reference server (the production arm)")
    fixture.add_argument("--out", type=Path, required=True, help="fixture file; never overwritten")
    fixture.add_argument("--repo-root", type=Path, default=root, help="source checkout whose docs are the corpus")
    fixture.set_defaults(func=cmd_workload)

    run = actions.add_parser("run", help="benchmark an already-running server (never starts/stops/leases a GPU)")
    run.add_argument("--url", required=True, help="OpenAI-compatible server base URL")
    run.add_argument("--manifest", type=Path,
                     help="exact manifest for the running server; auto-read from live engine cmdline otherwise")

    served = actions.add_parser(
        "measure", help="one command: take the GPU lease, start an arm with bc-serve, run, record, stop, release")
    served.add_argument("--build", type=Path, required=True,
                        help="build with bin/radiance and radiance_home/bin/bc-serve")
    served.add_argument("--config", required=True, help="named bc-serve config")
    served.add_argument("--native-config", type=Path, required=True, help="the arm's native YAML")
    served.add_argument("--configs", type=Path, help="configs directory (default: the checkout's)")
    served.add_argument("--model-root", type=Path, required=True)
    served.add_argument("--serve-work-root", type=Path, help="bc-serve's work root (default: --work-root)")
    served.add_argument("--allow-power-apply", action="store_true",
                        help="let bc-serve apply the config's power profile")
    served.add_argument("--power-profile", default="stock",
                        help="named power profile of the work root's power-profiles.yaml pinned into the arm's native "
                             "config (default: stock, so arms never differ by the root's default; `default` leaves "
                             "the profile the config and the root choose)")
    served.add_argument("--lease", default="gpu")
    served.add_argument("--ttl", default="1h")
    served.add_argument("--wait", action="store_true", help="queue for the lease")
    served.add_argument("--start-timeout", type=float, default=1200.0)

    for action in (run, served):
        action.add_argument("id")
        action.add_argument("--fixture", type=Path, help="reuse workloads: the file `workload fixture` wrote")
        action.add_argument("--no-record", dest="record", action="store_false",
                            help="keep the result in the run folder only; publish no run record")
        action.add_argument("--repo-root", type=Path, default=root,
                            help="source checkout for document slices and runner commit")
        action.add_argument("--work-root", type=Path, default=resolve_work_root())
        action.add_argument("--runs-root", type=Path, default=workloads.DEFAULT_RUNS)
        action.add_argument("--power-sample-seconds", type=float, default=None,
                            help="also sample every card's board watts at this interval for the whole run (off by default)")
        action.set_defaults(func=cmd_workload)
