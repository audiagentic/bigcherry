"""CLI presentation handlers for deterministic product diagnostics."""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path
from typing import Any, cast

from .. import __version__, check, doctor
from . import gfxoff_cmd
from ..core import paths, feature_states, feature_registry
from ..source import audit as source_audit
from ..release import records as releases


def cmd_doctor(args: Namespace) -> int:
    """Report migration assumptions without modifying source or build state."""
    try:
        gfxoff_report = gfxoff_cmd.inspect(
            sys_root=args.gfxoff_sys_root, floor_path=args.gfxoff_floor,
            engine_idle=args.gfxoff_idle_context, bdfs=args.gfxoff_bdf,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        gfxoff_report = {"unavailable": {"status": "unavailable", "reason": type(exc).__name__}}
    return doctor.main(as_json=args.json, gfxoff_report=gfxoff_report)


def cmd_status(args: Namespace) -> int:
    from .engine_scope import checkout_root
    root = checkout_root(args)
    revision, dirty = source_audit.git_revision(root)
    print(f"bigcherry {__version__}")
    print(f"  repo:     {paths.REPO_ROOT}")
    print(f"  checkout: {root}")
    print(f"  revision: {revision[:12]}{' (dirty state unknown)' if dirty is None else ' (dirty)' if dirty else ''}")
    print()
    run_dir = getattr(args, "run_dir", None)
    if run_dir is not None:
        snapshot = Path(run_dir) / feature_states.FILE_NAME
        try:
            states = feature_states.read_feature_states(snapshot)
            if not states:
                raise feature_states.FeatureStateError("empty native feature-state snapshot")
            engine = states[0]["engine"]
            feature_registry.require_coverage(engine, states)
            print(f"  feature states ({engine}; {snapshot}):")
            for item in states:
                print(f"    {item['feature_id']:<24} {item['state']:<9} {item['reason_code']}: {item['reason_detail']}")
            warnings = feature_registry.production_warnings(engine, states)
            for warning in warnings:
                print(f"  {warning}")
            if warnings and getattr(args, "strict_production_features", False):
                return 2
        except (feature_states.FeatureStateError, OSError, ValueError) as exc:
            print(f"  feature states unavailable: {exc}")
            return 2
    else:
        print("  feature states: no run selected (use --run-dir DIR)")
    print()
    records = releases.all_records()
    if not records:
        print("  no releases recorded yet")
        return 0
    print(f"  {'release':<16} {'stage':<12} {'audit':<7} manifest")
    for record in records:
        audit = (
            "pass" if record.audit.get("passed") else ("fail" if record.audit else "-")
        )
        print(
            f"  {record.slug():<16} {record.stage:<12} {audit:<7} {record.manifest_hash[:12] or '-'}"
        )
    return 0


def cmd_check(args: Namespace) -> int:
    report = cast(
        dict[str, Any],
        check.run_checks(
            root=paths.REPO_ROOT, tier=args.tier or "default", fail_fast=args.fail_fast
        ),
    )
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.json:
        Path(args.json).write_text(encoded, encoding="utf-8")
    else:
        for result in report["checks"]:
            print(check.format_result(result))
    return 0 if report["passed"] else 1
