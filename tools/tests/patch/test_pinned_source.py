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
