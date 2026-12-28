"""Where a patch's own offline tests are (RUM56): ``engines/<engine>/patches/<id>/tests``.

The tools that run a patch's tests by path ask here, so a test moved into its package is still run. Archived packages
(``patches/archive``) and reserved folders are never included.
"""
from __future__ import annotations

from pathlib import Path

from .registry import is_reserved_part


def package_test_files(repo_root: Path, engine: str, patch_id: str = "*") -> list[Path]:
    patches = repo_root / "engines" / engine / "patches"
    return sorted(path for path in patches.glob(f"{patch_id}/tests/test_*.py")
                  if not is_reserved_part(path.parent.parent.name))
