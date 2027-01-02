"""A git status that fails is unknown, never clean, and a relative or linked vendor root reads the pin (WSL12)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from bigcherry.cli import slice_lab_worktrees as lab
from bigcherry.core import workspace
from bigcherry.patch import pinned_source
from bigcherry.source import audit


def _status_fails(monkeypatch, module):
    """rev-parse answers, status does not."""
    monkeypatch.setattr(module, "_git", lambda *a, **k: None if "'status'" in str(a) else "a" * 40)


def test_a_failed_status_is_unknown_not_clean(tmp_path, monkeypatch):
    _status_fails(monkeypatch, workspace)
    assert workspace.source_identity(tmp_path) == ("a" * 40, None)
    _status_fails(monkeypatch, audit)
    monkeypatch.setenv("BC_WORK_ROOT", str(tmp_path / "work"))
    assert audit.git_revision(tmp_path) == ("a" * 40, None)
    assert audit.git_revision(tmp_path, check_dirty=False) == ("a" * 40, False)


def test_the_lab_inspection_script_reports_a_tree_git_cannot_read(tmp_path):
    repo = tmp_path / "repo"
    tree = tmp_path / "tree"
    git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)
    repo.mkdir()
    git("init", "-q")
    git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "--allow-empty", "-m", "one")
    git("remote", "add", "origin", str(repo))
    git("worktree", "add", "-q", "--detach", str(tree))
    index = Path(subprocess.run(["git", "-C", str(tree), "rev-parse", "--git-path", "index"], check=True,
                                capture_output=True, text=True).stdout.strip())
    (index if index.is_absolute() else tree / index).write_bytes(b"not an index")
    done = subprocess.run(["bash", "-s"], input=lab._inspect_script(str(repo)), capture_output=True, text=True)
    states = {Path(t.path).name: state for t, state in lab.parse_inspection(done.stdout)}
    assert states["tree"] == lab.UNKNOWN, done.stdout


def test_a_relative_or_linked_vendor_root_reads_the_pin(tmp_path, monkeypatch):
    real = tmp_path / "vendor"
    real.mkdir()
    (real / "a.cpp").write_text("working tree")
    pin = tmp_path / "pin"
    shutil.copytree(real, pin)
    (pin / "a.cpp").write_text("pinned")
    os.symlink(real, tmp_path / "link")
    monkeypatch.setattr(pinned_source, "pinned_checkout", lambda engine, vendor_root=None: pin)
    monkeypatch.chdir(tmp_path)
    for root, src in ((Path("vendor"), "vendor/a.cpp"), (tmp_path / "link", real / "a.cpp"), (real, "link/a.cpp")):
        assert pinned_source.read_pinned("llamacpp", src, vendor_root=root) == "pinned", (root, src)
