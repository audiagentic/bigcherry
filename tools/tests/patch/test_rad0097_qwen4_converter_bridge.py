"""Card-free application and fail-closed anchor checks."""
import runpy
from pathlib import Path
from bigcherry.patcher import apply_patch

ROOT = Path(__file__).resolve().parents[3]
PKG = ROOT / "engines/radiance/patches/rad0097_qwen4_converter_bridge"
MOD = runpy.run_path(str(PKG / "patch.py"))
PATCH = MOD["PATCHES"][0]


def test_patch_idempotent(tmp_path):
    target = tmp_path / PATCH.path
    target.parent.mkdir(parents=True)
    target.write_text(MOD["BEFORE"])
    assert apply_patch(PATCH, tmp_path).ok
    result = target.read_text()
    assert result == MOD["AFTER"]
    assert MOD["BEFORE"] in result
    assert 'gs("text_config.model_type")' in result
    assert "return RAD_E_UNSUPPORTED" in result
    second = apply_patch(PATCH, tmp_path)
    assert second.ok and not second.changed
    assert target.read_text() == result


def test_missing_anchor(tmp_path):
    target = tmp_path / PATCH.path
    target.parent.mkdir(parents=True)
    target.write_text("unrelated\n")
    assert not apply_patch(PATCH, tmp_path).ok
