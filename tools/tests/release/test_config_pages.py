"""The settings table of each layout page is the layout (tools/docs/generate_config_pages.py)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("generate_config_pages", ROOT / "tools/docs/generate_config_pages.py")
pages = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pages)


def test_settings_tables_match_the_layouts():
    stale = [str(page.relative_to(ROOT)) for page in pages.stale_pages(ROOT)]
    assert not stale, f"run python tools/docs/generate_config_pages.py: {stale}"


def test_a_changed_value_is_found(tmp_path):
    layout = tmp_path / "layouts/radiance/test/demo.yaml"
    page = tmp_path / pages.PAGES / "demo.md"
    layout.parent.mkdir(parents=True)
    page.parent.mkdir(parents=True)
    body = "cards: [0]\nserver: {kernels: liba}\nmodels:\n  m: {model: a/b.rad, tp: 1, kv-cache-dtype: i8}\n"
    body += "x-bigcherry:\n  schema: 1\n  ranks: [{arch: gfx1201, count: 1}]\n  memory: {host-kv-mib: auto}\n"
    layout.write_text(body)
    page.write_text(f"# demo\n\n{pages.HEADER}\n\nafter\n")
    new = pages.stale_pages(tmp_path)[page]
    assert "| `x-bigcherry.memory` | `host-kv-mib auto` |" in new and new.endswith("\n\nafter\n")
    page.write_text(new)
    assert not pages.stale_pages(tmp_path)
    layout.write_text(body.replace("i8", "bf16_i8"))
    assert list(pages.stale_pages(tmp_path)) == [page]
