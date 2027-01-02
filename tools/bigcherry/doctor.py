"""Machine-readable migration assumption audit (BC01)."""

from __future__ import annotations

import json
import subprocess
import tomllib
from pathlib import Path
from typing import cast

from .core import config as campaign_config, engines, paths
from .release import pin_status
from .patch import patchset, registry as patch_registry
from .core.context import ProjectContext


def _git(root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *args],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _resolve_upstream(root: Path, ref: str) -> str | None:
    if not (root / ".git").exists():
        return None
    return _git(root, "rev-parse", f"{ref}^{{commit}}")


def build_report(context: ProjectContext) -> dict[str, object]:
    raw = tomllib.loads(context.config_path.read_text(encoding="utf-8"))
    version = raw.get("version", 1)
    catalog = patchset.catalog(context.engine, directory=context.patches_root)
    kind_by_id = {
        d.patch_id: d.kind
        for d in patch_registry.load_registry(context.engine, context.patches_root).descriptors
    }
    patch_rows = [
        {
            "patch_id": item.patch_id,
            "order": item.order,
            "kind": kind_by_id.get(item.patch_id),
            "state": item.state,
            "upstream": item.upstream,
            "content_hash": item.content_hash,
            "requires": list(item.requires),
            "conflicts": list(item.conflicts),
            "tags": list(item.tags),
        }
        for item in catalog
    ]
    if version != 2:
        raise ValueError(
            f"{context.config_path}: unsupported recipes.toml version {version!r} "
            "-- only version 2 ([source.*]/[patch-set.*]) is supported"
        )
    recipes_report: list[dict[str, object]] = []
    loaded = campaign_config.load(context.config_path)
    for name, source in sorted(loaded.sources.items()):
        recipes_report.append(
            {
                "name": name,
                "schema": "v2",
                "ref": source.ref,
                "overlay": source.overlay,
                "patch_sets": list(source.patch_sets),
                "source_plan_status": "exact-patch-sets",
            }
        )
    status = _git(context.project_root, "status", "--porcelain")
    report: dict[str, object] = {
        "schema_version": 1,
        "engine": context.engine,
        "project": str(context.project_root),
        "bigcherry_revision": _git(context.project_root, "rev-parse", "HEAD"),
        "bigcherry_dirty": None if status is None else bool(status),   # None: git cannot say
        "config": {
            "path": str(context.config_path),
            "version": version,
            "pinned": raw.get("pinned"),
        },
        "upstream": {
            "legacy_checkout": str(context.vendor_root),
            "pinned_sha": _resolve_upstream(
                context.vendor_root, str(raw.get("pinned", ""))
            ),
            "host_local_object_repo": str(context.upstream_repo),
        },
        "patch_catalog": patch_rows,
        "classification": {
            "framework_candidates": [
                item.patch_id for item in catalog if item.state == "validated"
            ],
            "validated_framework_kind": [
                item.patch_id
                for item in catalog
                if kind_by_id.get(item.patch_id) == "framework" and item.state == "validated"
            ],
            "validated_nonframework_kind": [
                item.patch_id
                for item in catalog
                if kind_by_id.get(item.patch_id) != "framework" and item.state == "validated"
            ],
            "promoted_enhancements": [],
            "classification_status": "owner-review-required",
            "reason": "validated state/kind alone does not establish enhancement promotion",
        },
        "source_plans": recipes_report,
        "pin_status": _pin_status_section(context),
        # PA29 cutover (GPT design review req_964ec5fc21c14848): removed the
        # old "known_aliases: bigcherry-native_vs_bigcherry legacy_selector_
        # equal=True" claim. It is no longer true -- source.bigcherry now
        # composes serving-core (a real subset of the old framework
        # patch-set) plus validated-enhancements, while bigcherry-native
        # still composes the full framework set; asserting selector equality
        # here would contradict PA29's explicit no-alias/no-shim design.
        "roots": {
            "work": str(context.work_root),
            "artifacts": str(context.artifacts_root),
            "overlay": str(context.overlay_root),
            "patches": str(context.patches_root),
        },
    }
    return report


def _pin_status_section(context: ProjectContext) -> dict[str, object]:
    """RE48: the local pin verdict as a diagnostic section.

    Append-only and informational: doctor's exit code is unchanged (0), and
    the gate is `pin-status --strict` / `--complete`, not doctor."""
    repo_paths = pin_status.RepoPaths(
        repo_root=context.project_root,
        vendor_root=context.vendor_root,
        releases_dir=context.project_root / "releases",
        artifacts_dir=context.project_root / "artifacts",
        layout=context.layout,
    )
    status = pin_status.local_status(repo_paths)
    return {
        "verdict": status.verdict,
        "pinned_ref": status.pinned_ref,
        "pinned_sha": status.pinned_sha,
        "vendor_head": status.vendor_head,
        "marker_state": status.marker_state,
        "reasons": list(status.reasons),
    }


def build_reports() -> dict[str, dict[str, object]]:
    """One report per declared engine, keyed by engine name."""
    return {
        name: build_report(ProjectContext.resolve(engine=name))
        for name in engines.names(paths.REPO_ROOT)
    }


def main(*, as_json: bool = False, gfxoff_report: dict | None = None) -> int:
    reports = build_reports()
    if as_json:
        print(json.dumps({"schema_version": 2, "engines": reports,
                          "gfxoff": gfxoff_report if gfxoff_report is not None else {}},
                         indent=2, sort_keys=True))
        return 0
    for name, report in reports.items():
        config_report = cast("dict[str, object]", report["config"])
        patch_rows = cast("list[object]", report["patch_catalog"])
        print(f"[{name}]")
        print(f"BigCherry revision: {report['bigcherry_revision']}")
        print(
            f"Config: v{config_report['version']} pinned={config_report['pinned']}"
        )
        print(f"Patch modules: {len(patch_rows)}")
        print("Promoted enhancement set: none (owner/reviewer classification required)")
        pin_status_report = cast("dict[str, object]", report["pin_status"])
        verdict = pin_status_report["verdict"]
        vendor = str(pin_status_report["vendor_head"] or "none")[:12]
        print(
            f"Pin status: {verdict} "
            f"(pin {pin_status_report['pinned_ref']} vs vendor {vendor})"
        )
    if gfxoff_report:
        from .hardware.gfxoff import Verdict, format_verdict
        for bdf, row in gfxoff_report.items():
            if bdf == "unavailable":
                print("gfxoff: unavailable (probe failed)")
                continue
            print(format_verdict(Verdict(**row)))
    return 0
