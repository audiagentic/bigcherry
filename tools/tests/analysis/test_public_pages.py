"""The public fork pages (RUM81): the committed pages match the layouts, and a private name cannot slip in."""
from __future__ import annotations

import shutil

import pytest
import yaml

from bigcherry.analysis import public_pages, release_figures, variant_pages
from bigcherry.core.paths import REPO_ROOT


def test_the_committed_pages_match_and_name_nothing_private():
    errors, _ = public_pages.check()
    assert errors == []


@pytest.fixture
def tree(tmp_path):
    for folder in (public_pages.PAGES, public_pages.LAYOUTS):
        shutil.copytree(REPO_ROOT / folder, tmp_path / folder)
    for name in (public_pages.RECORDS.with_name("comparison_records.py"),
                 public_pages.RECORDS.with_name("comparison_gate.toml"), release_figures.DATA,
                 release_figures.RECORD, release_figures.README):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / name, tmp_path / name)
    (tmp_path / "docs/planning").mkdir(exist_ok=True)
    (tmp_path / "docs/planning/ABC12.md").write_text("", encoding="utf-8")
    return tmp_path


def _edit(tree, name, old, new):
    path = tree / public_pages.PAGES / name
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def test_a_changed_layout_makes_its_page_out_of_date(tree):
    layout = public_pages.layout_path(tree, "qwen4-tp3-iq8r")
    layout.write_text(layout.read_text(encoding="utf-8").replace("max-num-seqs: 8", "max-num-seqs: 6"), encoding="utf-8")
    layout.write_text(layout.read_text(encoding="utf-8").replace("kv-cache-dtype: i8", "kv-cache-dtype: bf16"),
                      encoding="utf-8")
    errors, notes = public_pages.check(tree)
    assert any("qwen4-35b-a3b.md: the settings block" in line for line in errors)
    assert any("qwen4-35b-a3b.md: no figures" in line for line in notes)
    release_figures.write(tree)
    assert public_pages.check(tree)[0] == []
    page = (tree / public_pages.PAGES / "models/qwen4-35b-a3b.md").read_text(encoding="utf-8")
    assert public_pages.NOT_MEASURED in page


def test_figures_changed_by_hand_fail(tree):
    _edit(tree, "models/muse-glimmer-1.5-30b.md", "| Everyday prompts, tokens a second |", "| Old figures |")
    assert any("muse-glimmer-1.5-30b.md: the figures block" in line for line in public_pages.check(tree)[0])


@pytest.mark.parametrize("planted", ["qwen4-tp3-iq8r", "ABC12", "rad0114", "see /work/bigcherry"])
def test_a_private_name_fails(tree, planted):
    _edit(tree, "without-p2p.md", "## Our cards", f"{planted}\n\n## Our cards")
    assert any("private name" in line for line in public_pages.check(tree)[0])


def test_a_link_that_would_break_in_the_fork_fails(tree):
    _edit(tree, "models/qwen4-35b-a3b.md", "(../BIGCHERRY_FEATURES.md)", "(../features.md)")
    assert any("broken link ../features.md" in line for line in public_pages.check(tree)[0])


def test_the_front_page_names_a_page_once():
    once = {"README.md": "[a](bigcherry/README.md)"}
    assert public_pages.broken_links(once) == []
    twice = {"README.md": "[a](bigcherry/README.md#one) [b](bigcherry/README.md#two)"}
    assert public_pages.broken_links(twice) == ["README.md: bigcherry/README.md is linked more than once"]


def test_a_settings_block_holds_what_bc_serve_requires():
    for model in public_pages.models():
        doc = yaml.safe_load(public_pages.settings(REPO_ROOT, model).strip().removeprefix("```yaml").removesuffix("```"))
        assert doc["server"]["host"] == "127.0.0.1" and doc["server"]["port"]
        assert doc["x-bigcherry"]["description"]


def test_every_model_page_names_the_file_it_loads_at_a_fixed_revision():
    for model in public_pages.models():
        file = model["file"]
        assert len(file["revision"]) == 40
        page = (REPO_ROOT / public_pages.PAGES / "models" / f"{model['slug']}.md").read_text()
        assert f"https://huggingface.co/{file['repo']}/blob/{file['revision']}/{file['name']}" in page


def test_a_changed_layout_makes_its_diagram_out_of_date(tree):
    layout = public_pages.layout_path(tree, "qwen27b-tp3-long-q8")
    layout.write_text(layout.read_text(encoding="utf-8").replace("max-num-seqs: 8", "max-num-seqs: 6"), encoding="utf-8")
    assert any("qwen3.8-27b.svg: the diagram block" in line for line in public_pages.check(tree)[0])
    public_pages.write(tree)
    drawn = (tree / public_pages.PAGES / "models/qwen3.8-27b.svg").read_text(encoding="utf-8")
    assert "6 sessions" in drawn
    assert not any("diagram" in line for line in public_pages.check(tree)[0])


def test_every_model_page_shows_its_diagram_once():
    for model in public_pages.models():
        page = (REPO_ROOT / public_pages.PAGES / "models" / f"{model['slug']}.md").read_text(encoding="utf-8")
        assert page.count(f"]({model['slug']}.svg)") == 1 and "```mermaid" not in page


def test_the_reference_model_pages_show_a_drawing_of_every_config_and_production_layout():
    drawn = public_pages.reference_images(REPO_ROOT)
    images = REPO_ROOT / public_pages.REFERENCE / "images"
    assert sorted(path.name for path in drawn) == sorted(path.name for path in images.glob("*.svg"))
    for model in public_pages.models():
        page = (REPO_ROOT / public_pages.REFERENCE / f"{model['slug']}.md").read_text(encoding="utf-8")
        assert page.count(f"](images/{model['layout']}.svg)") == 1
    single = drawn[public_pages.REFERENCE / "images/qwen4-r9700-iq4r.svg"]
    assert "1 card runs every layer" in single and "Shares added" not in single


def test_the_drawings_of_test_layouts_say_only_what_their_shape_does():
    drawn = {path.stem: text for path, text in public_pages.reference_images(REPO_ROOT).items()}
    for name in ("flashnext-r9700", "qwen4-r9700-iq4r"):
        assert "Run all layers" in drawn[name] and "Read the prompt" not in drawn[name]
    for name in ("flashnext-tp2xtx", "flashnext-tp2xtx-r9700"):
        assert "Exchange" in drawn[name] and ">All layers<" not in drawn[name]
        assert "2 engine cards share every layer" in drawn[name]
    assert "Exchange" in drawn["qwen27b-2xtx"]


def test_every_documented_test_layout_has_a_public_page_named_after_its_cards():
    found = variant_pages.variants(REPO_ROOT)
    configs = {p.stem for p in (REPO_ROOT / public_pages.REFERENCE / "configs").glob("*.md")}
    production = {m["layout"] for m in public_pages.models()}
    assert {v["layout"].stem for v in found} == configs - production
    assert len({v["slug"] for v in found}) == len(found)
    for variant in found:
        page = (REPO_ROOT / public_pages.PAGES / "models/test" / f"{variant['slug']}.md").read_text(encoding="utf-8")
        assert "A test layout" in page and variant["layout"].stem not in page.replace(variant_pages.SOURCE, "").split("](")[0]
        model = (REPO_ROOT / public_pages.PAGES / "models" / f"{variant['entry']['slug']}.md").read_text(encoding="utf-8")
        assert f"](test/{variant['slug']}.md)" in model


def test_a_tree_without_the_config_pages_keeps_the_committed_test_pages(tree):
    before = sorted((tree / public_pages.PAGES / "models/test").glob("*"))
    assert before and variant_pages.generated(tree) is None
    public_pages.write(tree)
    assert sorted((tree / public_pages.PAGES / "models/test").glob("*")) == before
