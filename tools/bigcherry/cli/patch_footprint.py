"""CLI for deterministic per-source patch footprint reports."""

from __future__ import annotations

import sys
from pathlib import Path

from ..analysis import patch_footprint


def cmd_patch_footprint(args) -> int:
    try:
        report = patch_footprint.collect(args.engine)
        patch_footprint.publish(report, args.out_dir)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"patch-footprint: {exc}", file=sys.stderr)
        return 1
    print(
        f"patch-footprint: generated {report['totals']['composed_patches']} composed patches, "
        f"{report['totals']['anchors']} anchor edits, "
        f"{report['totals']['upstream_files']} upstream files in {args.out_dir}"
    )
    return 0
