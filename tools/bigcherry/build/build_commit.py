"""Which source commit a build came from, written into its metadata and read back.

The build tool records, next to the build ids and hashes, the commit of the BigCherry tree it built from, whether that
tree had uncommitted changes, and which paths. ``build-commit <build dir>`` reads it back: the commit, the dirty flag
and how many commits origin/main is ahead of it, so a window script can tell a build that predates a merge.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

COMMIT_KEY = "bigcherry_commit"
DIRTY_KEY = "bigcherry_dirty"
DIRTY_PATHS_KEY = "bigcherry_dirty_paths"


def _git(repo: Path, *args: str) -> str | None:
    try:
        child = subprocess.Popen(["git", "-C", str(repo), *args], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    except OSError:
        return None
    out, _ = child.communicate()
    return out if child.returncode == 0 else None


def capture_source_state(repo: Path) -> dict[str, Any]:
    """Commit, dirty flag and dirty paths of ``repo``; the commit is None where git cannot say."""
    commit = _git(repo, "rev-parse", "HEAD")
    status = _git(repo, "status", "--porcelain", "--untracked-files=no", "-z")
    if commit is None or status is None:
        return {COMMIT_KEY: None, DIRTY_KEY: None, DIRTY_PATHS_KEY: []}
    entries = [e for e in status.split("\0") if e]
    paths: list[str] = []
    skip = False
    for entry in entries:
        if skip:                      # the origin half of a rename or copy follows its entry
            skip = False
            paths.append(entry)
            continue
        paths.append(entry[3:])
        skip = entry[0] in "RC" or entry[1] in "RC"
    return {COMMIT_KEY: commit.strip(), DIRTY_KEY: bool(paths), DIRTY_PATHS_KEY: sorted(paths)}


def metadata_file(build: Path) -> Path | None:
    preferred = build / "bigcherry-build-metadata-radiance.json"
    if preferred.is_file():
        return preferred
    found = sorted(build.glob("bigcherry-build-metadata-*.json"))
    return found[0] if found else None


def read_build_commit(build: Path, repo: Path) -> dict[str, Any]:
    """What the build's metadata says about its source, plus how far origin/main is ahead of that commit."""
    path = metadata_file(build)
    meta = json.loads(path.read_text(encoding="utf-8")) if path else {}
    commit = meta.get(COMMIT_KEY)
    behind = None
    if commit:
        out = _git(repo, "rev-list", "--count", f"{commit}..origin/main")
        behind = int(out.strip()) if out and out.strip().isdigit() else None
    return {"commit": commit, "dirty": meta.get(DIRTY_KEY), "dirty_paths": meta.get(DIRTY_PATHS_KEY) or [],
            "behind_origin_main": behind}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="build-commit", description=__doc__.splitlines()[0])
    parser.add_argument("build", type=Path, help="a build directory (holds bigcherry-build-metadata-*.json)")
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="a checkout to count origin/main against (default: here)")
    parser.add_argument("--json", action="store_true", help="print one JSON object")
    args = parser.parse_args(argv)
    info = read_build_commit(args.build, args.repo)
    if args.json:
        print(json.dumps(info, sort_keys=True))
    elif info["commit"]:
        print(f"commit {info['commit']}")
        print(f"dirty {'unknown' if info['dirty'] is None else str(info['dirty']).lower()}")
        for p in info["dirty_paths"]:
            print(f"dirty-path {p}")
        print(f"behind-origin-main {'unknown' if info['behind_origin_main'] is None else info['behind_origin_main']}")
    if not info["commit"]:
        print("build-commit: the build records no source commit (built before it was recorded, or git could not say)",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
