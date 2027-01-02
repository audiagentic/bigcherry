"""Keep engine documentation aligned with the current repository inventory."""
from __future__ import annotations

import re
import tomllib
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]


def test_engine_reference_pins_match_sources() -> None:
    radiance = tomllib.loads((ROOT / "engines/radiance/recipes.toml").read_text(encoding="utf-8"))
    llama = tomllib.loads((ROOT / "config/recipes.toml").read_text(encoding="utf-8"))
    engines = ROOT / "docs/reference/engines"

    assert f"**v{radiance['pinned-version']}**" in (
        engines / "radiance/README.md").read_text(encoding="utf-8")
    deprecated = (engines / "llamacpp/README.md").read_text(encoding="utf-8")
    assert f"`{llama['pinned']}`" in deprecated
    assert "deprecated" in deprecated.splitlines()[0].lower()


def test_current_entry_page_links() -> None:
    pages = [
        "README.md",
        "GETTING_STARTED.md",
        "docs/reference/engines/radiance/IMPLEMENTATION_NOTES.md",
        "docs/reference/engines/llamacpp/BUILD.md",
        "engines/radiance/README.md",
        "docs/reference/README.md",
        "docs/reference/START_HERE.md",
        "docs/reference/engines/radiance/README.md",
        "docs/reference/engines/radiance/RUNBOOK.md",
        "docs/reference/engines/radiance/PARITY.md",
        "docs/reference/engines/radiance/LAYOUTS.md",
        "docs/reference/engines/radiance/models/qwen3.8-flash-next.md",
        "docs/reference/engines/radiance/models/qwen3.8-27b.md",
        "docs/reference/engines/radiance/models/qwen3.6-35b-a3b.md",
        "docs/reference/engines/radiance/models/qwen4-35b-a3b.md",
        "docs/reference/engines/radiance/models/muse-glimmer-1.5-30b.md",
        "docs/reference/engines/radiance/models/README.md",
    ]
    for path in pages:
        page = ROOT / path
        for match in re.finditer(r"(?<!!)\[[^]]+\]\(([^)]+)\)", page.read_text(encoding="utf-8")):
            destination = match.group(1).split("#", 1)[0]
            if not destination or destination.startswith(("http://", "https://", "mailto:")):
                continue
            assert (page.parent / unquote(destination)).exists(), f"{path}: {destination}"


def test_kernel_catalog_has_no_host_paths() -> None:
    for name in ("KERNEL_CATALOG.md", "kernel-catalog.json"):
        text = (ROOT / "docs/reference/engines/radiance" / name).read_text(encoding="utf-8")
        assert not any(f"/{root}/" in text for root in ("work", "mnt", "home")), name


def test_kernel_catalog_evidence_files_exist() -> None:
    import json
    data = json.loads((ROOT / "docs/reference/engines/radiance/kernel-catalog.json").read_text(encoding="utf-8"))
    names = {n for m in data["models"] for rows in m["cards"].values() for r in rows for n in r["evidence"]}
    assert names
    for name in names:
        assert (ROOT / "docs/evidence/2026-12-06-kernel-sweep" / name).is_file(), name


def test_planning_landing_page_is_generated_from_the_active_items() -> None:
    from docs import generate_planning_index as index

    assert index.render() == index.render()
    assert (ROOT / "docs/planning/README.md").read_text(encoding="utf-8") == index.render(), (
        "run tools/docs/generate_planning_index.py")
