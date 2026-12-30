"""The pinned tree comes from the pin the recipes declare, wherever the shared vendor checkout's HEAD has moved."""
from __future__ import annotations

import subprocess

import pytest

from bigcherry import recipes
from bigcherry.patch import pinned_source


def _git(root, *args):
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                          capture_output=True, check=True, text=True).stdout.strip()


def _commit(root, text):
    (root / "a.txt").write_text(text, encoding="utf-8")
    _git(root, "add", "a.txt")
    _git(root, "commit", "-qm", text)
    return _git(root, "rev-parse", "HEAD")


@pytest.fixture
def vendor(tmp_path, monkeypatch):
    monkeypatch.setenv("BC_WORK_ROOT", str(tmp_path / "work"))
    root = tmp_path / "vendor"
    root.mkdir()
    _git(root, "init", "-q")
    pin = _commit(root, "pinned")
    _commit(root, "newer")  # HEAD has moved on, as after another branch's pin bump
    monkeypatch.setattr(recipes, "pinned", lambda path: pin)
    return root


def test_reads_the_declared_pin_not_head(vendor, tmp_path):
    tree = pinned_source.pinned_checkout("radiance", vendor_root=vendor)
    assert (tree / "a.txt").read_text(encoding="utf-8") == "pinned"
    assert pinned_source.read_pinned("radiance", vendor / "a.txt", vendor_root=vendor) == "pinned"
    pinned_source.copy_pinned("radiance", vendor / "a.txt", tmp_path / "copy", vendor_root=vendor)
    assert (tmp_path / "copy").read_text(encoding="utf-8") == "pinned"


def test_a_checkout_without_the_pin_fails(vendor, monkeypatch):
    monkeypatch.setattr(recipes, "pinned", lambda path: "0" * 40)
    with pytest.raises(pinned_source.PinMissingError, match="does not hold the declared radiance pin"):
        pinned_source.pinned_checkout("radiance", vendor_root=vendor)


def _read_tree(args):
    from bigcherry.source.pinned_tree import pinned_tree
    repository, revision = args
    path = pinned_tree("radiance", revision, repository=repository)
    return path, (path / "a.txt").read_text()


def test_concurrent_readers_and_independent_revisions(vendor, tmp_path):
    import sys
    from bigcherry.source.pinned_tree import copy_writable

    pin = _git(vendor, "rev-parse", "HEAD~")
    probe = """from pathlib import Path
import sys
from bigcherry.source.pinned_tree import pinned_tree
tree = pinned_tree("radiance", sys.argv[2], repository=Path(sys.argv[1]))
print(tree, (tree / "a.txt").read_text(), sep=chr(10))
"""
    workers = [subprocess.Popen([sys.executable, "-c", probe, str(vendor), pin],
                                stdout=subprocess.PIPE, text=True) for _ in range(8)]
    results = [worker.communicate(timeout=60)[0].splitlines() for worker in workers]
    assert all(worker.returncode == 0 for worker in workers)
    tree = tmp_path / "work/pins/radiance" / pin
    assert results == [[str(tree), "pinned"]] * 8
    assert list(tree.parent.iterdir()) == [tree]
    assert not (tree / "a.txt").stat().st_mode & 0o222
    other, text = _read_tree((vendor, "HEAD"))
    assert other != tree and text == "newer"
    copy_writable(tree / "a.txt", tmp_path / "editable")
    (tmp_path / "editable").write_text("changed")
    assert (tree / "a.txt").read_text() == "pinned"


def test_incomplete_unpack_is_never_published(vendor, tmp_path, monkeypatch):
    from bigcherry.source import pinned_tree

    def interrupted(mirror, commit, target):
        (target / "partial").touch()
        raise InterruptedError

    monkeypatch.setattr(pinned_tree, "_unpack", interrupted)
    with pytest.raises(InterruptedError):
        pinned_tree.pinned_tree("radiance", repository=vendor)
    assert not list((tmp_path / "work/pins/radiance").iterdir())


def test_apply_rejects_links_into_pins(vendor, tmp_path, capsys):
    from argparse import Namespace
    from bigcherry.cli.patch import cmd_apply
    tree = pinned_source.pinned_checkout("radiance", vendor_root=vendor)
    alias = tmp_path / "alias"
    alias.symlink_to(tree)
    assert cmd_apply(Namespace(llama_root=str(alias))) == 2
    assert "pinned source" in capsys.readouterr().err
