"""The front-page tables are written from the release test's result line (RUM88)."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from bigcherry.analysis import public_pages, release_figures
from bigcherry.core.paths import REPO_ROOT


def git(tree: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(tree), *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture()
def tree(tmp_path: Path) -> Path:
    for part in ("tools/lab/radiance", "layouts/radiance", "docs/public/radiance"):
        shutil.copytree(REPO_ROOT / part, tmp_path / part, ignore=shutil.ignore_patterns("__pycache__"))
    for part in (release_figures.README, release_figures.RECORD):
        (tmp_path / part).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO_ROOT / part, tmp_path / part)
    # The repository README shows the table only where it carries the markers; give the copy a pair whatever it says today.
    readme = tmp_path / release_figures.README
    if not release_figures.BLOCK.search(readme.read_text(encoding="utf-8")):
        readme.write_text(readme.read_text(encoding="utf-8") + "\n<!-- generated:peaks -->\n<!-- /generated -->\n",
                          encoding="utf-8")
    (tmp_path / release_figures.DATA).parent.mkdir(parents=True)
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", "layouts")
    git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "layouts as tested")
    return tmp_path


def newest_row(tree: Path) -> str:
    """The record's newest row, read under today's layout names: a renamed layout has no row until its first Gate E."""
    return release_figures.passed_rows(tree)[-1].replace("qwen4-tp2-xtx-iq8r", "qwen4-tp3-iq8r")


def line(tree: Path, release: str = "9999.0.0") -> str:
    """The newest real row of the record, renamed and given known long-prompt clauses."""
    row = newest_row(tree)
    row = release + " |" + row.split(" |", 1)[1]
    row = re.sub(r"; long [\w.-]+: prefill=\d+ prompt=\d+ kv=\d+", "", row)
    long = "".join(f"; long {m['layout']}: prefill=7000 prompt=31900 kv=123456" for m in public_pages.models(tree))
    row = re.sub(r"\blayouts [0-9a-f]+", "layouts " + git(tree, "rev-parse", "HEAD"), row)
    head, tail = row.rsplit(") payload", 1)
    return f"{head}{long}) payload{tail}"


def test_the_recorded_row_holds_quick_and_load_figures_of_every_production_layout(tree):
    release, found = release_figures.result(tree, newest_row(tree))
    for model in public_pages.models(tree):
        assert {*release_figures.DECODE, "quick_prefill"} <= found[model["layout"]].keys(), model["layout"]


def test_one_command_writes_every_table_and_a_second_run_changes_nothing(tree, tmp_path):
    source = tmp_path / "result"
    source.write_text(line(tree) + "\n")
    release_figures.record(tree, source, "2027-01-02")
    for page in (tree / release_figures.README, tree / public_pages.PAGES / "README.md"):
        text = page.read_text()
        assert "BC Radiance 9999.0.0, 2 January 2027" in text and "7,000 (1 client, 32K-token prompt)" in text
        assert "8 clients, repetitive text); everyday prompts " in text and "123,456" in text
    assert release_figures.check(tree) == []
    assert release_figures.record(tree, source, "2027-01-02") == [str(release_figures.DATA)]


def test_a_row_newer_than_the_kept_one_and_a_figure_changed_by_hand_fail_the_check(tree, tmp_path):
    source = tmp_path / "result"
    source.write_text(line(tree) + "\n")
    release_figures.record(tree, source, "2027-01-02")
    readme = tree / release_figures.README
    readme.write_text(readme.read_text().replace("123,456", "123,457", 1))
    record = tree / release_figures.RECORD
    record.write_text(record.read_text() + f"| {line(tree, '9999.1.0')} |\n")
    errors = release_figures.check(tree)
    assert len(errors) == 2 and "newest PASS row" in errors[0] and "out of date" in errors[1]


def test_a_result_without_a_figure_is_refused_by_name(tree, tmp_path):
    source = tmp_path / "result"
    source.write_text(line(tree).replace("kv=123456", "kv=-", 1) + "\n")
    first = public_pages.models(tree)[0]["layout"]
    with pytest.raises(ValueError, match=f"{first}: kv_tokens"):
        release_figures.record(tree, source, "2027-01-02")


def test_a_layout_changed_since_the_test_shows_no_old_figure(tree, tmp_path):
    source = tmp_path / "result"
    source.write_text(line(tree) + "\n")
    release_figures.record(tree, source, "2027-01-02")
    path = public_pages.layout_path(tree, "qwen4-tp3-iq8r")
    path.write_text(path.read_text().replace("kv-cache-dtype: i8", "kv-cache-dtype: bf16"))
    row = release_figures.cells(tree, next(m for m in public_pages.models(tree) if m["layout"] == path.stem),
                                release_figures.data(tree))
    assert row["decode"] == "not measured yet with today's settings" and row["kv_tokens"] == "-"
    # the same result again must not stamp the old figures with the new settings
    release_figures.record(tree, source, "2027-01-03")
    release_figures.write(tree)
    assert "not measured yet with today's settings" in (tree / release_figures.README).read_text()


def test_a_result_of_uncommitted_layouts_is_refused(tree, tmp_path):
    source = tmp_path / "result"
    source.write_text(re.sub(r"(\blayouts [0-9a-f]+)", r"\1+local", line(tree)) + "\n")
    with pytest.raises(ValueError, match="committed layouts revision"):
        release_figures.record(tree, source, "2027-01-02")


def test_the_reference_pages_take_cache_and_session_from_the_result(tree, tmp_path):
    for name, block in (("README.md", "sizes"), ("qwen3.8-flash-next.md", "release")):
        target = tree / public_pages.REFERENCE / name
        (target.parent / "images").mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO_ROOT / public_pages.REFERENCE / name, target)
        marker = f"<!-- generated:{block} -->\n"   # as above: the repository's page may not carry the block today
        if marker not in target.read_text(encoding="utf-8"):
            target.write_text(target.read_text(encoding="utf-8") + f"\n{marker}<!-- /generated -->\n", encoding="utf-8")
    source = tmp_path / "result"
    source.write_text(line(tree) + "\n")
    release_figures.record(tree, source, "2027-01-02")
    page = (tree / public_pages.REFERENCE / "qwen3.8-flash-next.md").read_text()
    assert "Shared KV cache: 123,456 tokens. Longest session: 123,456 tokens." in page
    assert "| [Qwen3.8-Flash-Next](qwen3.8-flash-next.md) | 123,456 | 123,456 |" in (
        tree / public_pages.REFERENCE / "README.md").read_text()
    assert release_figures.check(tree) == []


def test_the_record_reader_takes_rows_with_and_without_outer_bars_and_past_prose(tmp_path):
    record = tmp_path / release_figures.RECORD
    record.parent.mkdir(parents=True)
    record.write_text("| Release | Id |\n|---|---|\n| 1.0.0 | a | PASS (x) |\n1.1.0 | b | PASS (y)\n\n"
                      "1.1.0: a note that quotes | PASS | in prose.\n\n| 1.2.0 | c | FAIL: z |\n| 1.3.0 | d | PASS (w) |\n")
    assert release_figures.passed_rows(tmp_path) == ["1.0.0 | a | PASS (x)", "1.1.0 | b | PASS (y)",
                                                     "1.3.0 | d | PASS (w)"]
