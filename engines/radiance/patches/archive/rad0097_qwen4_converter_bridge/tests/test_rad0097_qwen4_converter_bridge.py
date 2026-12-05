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


def test_bridge_preserves_existing_rows_and_options():
    # An exact fork import may add declarations, never subtract existing rows
    # or built-in option vocabulary from the matched pinned source.
    import re
    for path, hunks in MOD["EDITS"].items():
        if path not in {"libr4d/r4d_rows.cpp", "libr4d/r4d_plugin.h", "libr4d/CMakeLists.txt"}:
            continue
        for before, after in hunks:
            tokens = lambda s: set(re.findall(r'"([^"\n]+)"', s))
            assert tokens(before) <= tokens(after), path


def test_serving_kv_vocabulary_preserved():
    # main's full built-in enum; i4r/i6r remain governed by their existing
    # independent guards. Qwen4 adds no global cache-format admission gate.
    source = (ROOT / "engines/radiance/components/serving/serving.cpp").read_text()
    start = source.index('add("engine.kv_cache_dtype"')
    block = source[start:source.index(";", start)]
    for dtype in ("bf16", "fp8", "fp8_v4", "k6_v4", "bf16_fp8", "bf16_i8", "i8"):
        assert f'"{dtype}"' in block
