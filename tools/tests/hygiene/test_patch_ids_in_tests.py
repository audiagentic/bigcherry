"""RUM56: archiving a patch should need no edit of a test.

A patch's own tests are in its package (``engines/radiance/patches/<id>/tests``) and move with it. So a test there names
only its own patch and what it ``requires``, and a test under ``tools/tests`` names no live patch: use a made-up id
(``rad0000_example``). The files below read real packages; each is an edit that archiving those patches will need.
"""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PATCHES = REPO / "engines/radiance/patches"
PATCH_ID = re.compile(r"\brad\d{4}_[a-z0-9_]+")

NAMES_LIVE_PATCHES = {
    "tools/tests/build/test_build_evidence_gate.py": "builds evidence records for two real packages",
    "tools/tests/cli/test_engine_scope.py": "the engine-scoped listing of the real catalogue",
    "tools/tests/core/test_environment_settings.py": "reads the environment variables a real package adds",
    "tools/tests/lab/test_ltx_tp3_builder_patch.py": "a lab patch built beside a real package",
    "tools/tests/patch/test_diagnostic_promotion.py": "promotes a real diagnostic package",
    "tools/tests/patch/test_engine_registry_isolation.py": "the real registry, two engines",
    "tools/tests/patch/test_qwen4_whole_expert_composition.py": "composes two independent packages",
    "tools/tests/patch/test_radiance_patch_packages.py": "rules over named packages of the catalogue",
    "tools/tests/patch/test_radiance_source_classes.py": "which real packages each source may hold",
    "tools/tests/patch/test_rcs29_native_fold.py": "a component against a package's owned headers",
    "tools/tests/patch/test_unit_ownership.py": "the declared architectures of a real package",
    "tools/tests/patch/test_vtp14_n2_tp_ownership.py": "four packages that no one of them requires all of",
    "tools/tests/release/test_attn_prefill_in_libr3d_bc.py": "a component against a package's owned headers",
    "tools/tests/release/test_patch_promote.py": "promotion edits of the real recipes",
}


def live_patches() -> dict[str, list[str]]:
    """Each live patch and what it requires."""
    return {manifest.parent.name: tomllib.loads(manifest.read_text(encoding="utf-8")).get("requires", [])
            for manifest in PATCHES.glob("rad*/patch.toml")}


def named(path: Path, live: dict[str, list[str]]) -> set[str]:
    return set(PATCH_ID.findall(path.read_text(encoding="utf-8"))) & live.keys()


def closure(patch: str, live: dict[str, list[str]]) -> set[str]:
    found, todo = set(), [patch]
    while todo:
        current = todo.pop()
        if current not in found:
            found.add(current)
            todo.extend(live.get(current, []))
    return found


def test_central_tests_name_no_live_patch() -> None:
    live = live_patches()
    naming = {path.relative_to(REPO).as_posix() for path in (REPO / "tools/tests").rglob("*.py") if named(path, live)}
    new = sorted(naming - NAMES_LIVE_PATCHES.keys())
    assert not new, f"move the test into its patch's package, or use a made-up id: {new}"
    stale = sorted(NAMES_LIVE_PATCHES.keys() - naming)
    assert not stale, f"no longer names a live patch; remove from the list: {stale}"


def test_a_package_test_names_only_its_patch_and_what_it_requires() -> None:
    live = live_patches()
    assert live
    wrong = {path.relative_to(REPO).as_posix(): sorted(other)
             for patch in live
             for path in (PATCHES / patch).glob("tests/*.py")
             if (other := named(path, live) - closure(patch, live))}
    assert not wrong, f"add the patch to `requires`, or make the test central: {wrong}"
