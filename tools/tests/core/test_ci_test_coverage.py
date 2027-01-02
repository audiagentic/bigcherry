"""Every directory of tests has a hosted job that runs it (BU11): a new one is not silently left out."""

from __future__ import annotations

from bigcherry.core.paths import REPO_ROOT


def test_every_test_directory_is_run_by_a_workflow():
    # Only command lines count: a path in a trigger list ("- 'tools/tests/x/**'") runs nothing.
    commands = " ".join(line for path in (REPO_ROOT / ".github/workflows").glob("*.yml")
                        for line in path.read_text(encoding="utf-8").splitlines()
                        if not line.strip().startswith(("-", "#")) and "/**" not in line)
    folders = {p.relative_to(REPO_ROOT / "tools/tests").parts[0]
               for p in (REPO_ROOT / "tools/tests").rglob("test_*.py") if len(p.relative_to(REPO_ROOT / "tools/tests").parts) > 1}
    missing = sorted(f for f in folders
                     if f"tools/tests/{f}" not in commands and f"tools.tests.{f}." not in commands)
    assert not missing, f"no workflow runs tools/tests/{missing}"
