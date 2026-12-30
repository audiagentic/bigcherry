"""Immutable per-commit engine sources shared by worktrees on this host."""
from __future__ import annotations

import errno
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tarfile
import tempfile

from .. import recipes
from ..core.context import ProjectContext


class PinMissingError(Exception):
    """Missing test inputs are errors even for callers that skip on RuntimeError."""


def _unpack(mirror: Path, commit: str, target: Path) -> None:
    with tempfile.TemporaryFile(dir=target.parent) as archive:
        subprocess.run(["git", "-C", str(mirror), "archive", "--format=tar", commit],
                       stdout=archive, check=True)
        archive.seek(0)
        with tarfile.open(fileobj=archive) as files:
            files.extractall(target, filter="data")
    for path in target.rglob("*"):
        if not path.is_symlink() and path.is_file():
            path.chmod(stat.S_IMODE(path.stat().st_mode) & ~0o222)


def copy_writable(src, dst):
    """A copy2 replacement for both individual files and copytree(copy_function=...)."""
    copied = Path(shutil.copy2(src, dst))
    copied.chmod(copied.stat().st_mode | stat.S_IWUSR)
    return str(copied)


def pinned_tree(engine: str, revision: str | None = None, *, repository: Path | None = None) -> Path:
    context = ProjectContext.resolve(engine=engine)
    mirror = repository or context.upstream_repo
    revision = revision or recipes.pinned(context.config_path)
    result = subprocess.run(["git", "-C", str(mirror), "rev-parse", "--verify", "--quiet",
                             "--end-of-options", f"{revision}^{{commit}}"], capture_output=True, text=True)
    if result.returncode:
        raise PinMissingError(f"{mirror} does not hold the declared {engine} pin {revision}. "
                              f"Run bigcherry --engine {engine} pull --mirror-only --ref {revision}")
    commit = result.stdout.strip()
    root = context.work_root / "pins" / engine
    target = root / commit
    if target.is_symlink():
        raise ValueError(f"symlink in pin cache: {target}")
    if not target.is_dir():
        root.mkdir(parents=True, exist_ok=True)
        temp = Path(tempfile.mkdtemp(prefix=f".{commit[:12]}-", dir=root))
        try:
            _unpack(mirror, commit, temp)
            try:
                temp.rename(target)
            except OSError as exc:
                if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not target.is_dir() or target.is_symlink():
                    raise
        finally:
            if temp.exists():
                shutil.rmtree(temp)
    os.utime(target)
    return target
