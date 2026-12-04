"""Offline checks of the pinned fork payload and fail-closed anchors."""
import runpy
from pathlib import Path
from bigcherry.patcher import apply_patch

ROOT = Path(__file__).resolve().parents[3]
PKG = ROOT / "engines/radiance/patches/rad0097_qwen4_converter_bridge"
MOD = runpy.run_path(str(PKG / "patch.py"))


def test_patch_idempotent(tmp_path):
    for patch in MOD["PATCHES"]:
        target = tmp_path / patch.path
        target.parent.mkdir(parents=True, exist_ok=True)
        if not patch.create:
            hunks = MOD["EDITS"][patch.path]
            target.write_text("\n// fixture gap\n".join(before for before, _ in hunks))
            expected = "\n// fixture gap\n".join(after for _, after in hunks)
        else:
            expected = (PKG / (target.name + ".src")).read_text()
        first = apply_patch(patch, tmp_path)
        assert first.ok, first
        assert target.read_text() == expected
        second = apply_patch(patch, tmp_path)
        assert second.ok and not second.changed
        assert target.read_text() == expected


def test_missing_anchor(tmp_path):
    patch = MOD["PATCHES"][0]
    target = tmp_path / patch.path
    target.parent.mkdir(parents=True)
    target.write_text("unrelated\n")
    assert not apply_patch(patch, tmp_path).ok
