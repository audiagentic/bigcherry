"""Check layouts against a release, with no card and no model file (RSC52).

``bc-serve explain`` gives the engine the layout first and looks for cards afterwards. With an empty sys root, a layout the
release reads ends at "KFD topology missing"; one it does not read (an unknown option or key, a bad value) ends earlier.
This says nothing about budgets or kernel choices: those need cards and models.

    python3 layout_check.py --release-root DIR [--release-version X.Y.Z] [--layouts DIR] [--production-only]

DIR holds radiance_home/bin/bc-serve: an unpacked release bundle or a lane build. With ``--release-version``, a layout
whose ``x-bigcherry.min-release`` is newer is not run: a test layout is listed, a production layout fails, because it may
not need a release that is not published.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

READ = "bc-serve: KFD topology missing"
MIN_RELEASE = re.compile(r"^x-bigcherry:[^\n]*\n(?:(?:[ \t#][^\n]*)?\n)*?  min-release:[ \t]*[\"']?(\d+\.\d+\.\d+)", re.M)
HEAT = re.compile(r"@layouts/heat/([^\s\"',}\]]+)")


def min_release(text: str) -> str | None:
    found = MIN_RELEASE.search(text)
    return found.group(1) if found else None


def missing_heat(text: str, layouts: Path) -> list[str]:
    """The heat files the layout names that ``layouts``/heat does not hold; detection stops before explain reads them."""
    named = {name for line in text.splitlines() for name in HEAT.findall(line.split("#", 1)[0])}
    return sorted(name for name in named if not (layouts / "heat" / name).is_file())


def version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split("."))


def check(release_root: Path, layouts: Path, release_version: str | None, production_only: bool) -> tuple[list[str], list[str]]:
    """(failures, notes) over the layouts of ``layouts``/{production,test}."""
    serve = release_root.resolve() / "radiance_home" / "bin" / "bc-serve"
    if not serve.is_file():
        raise SystemExit(f"layout-check: no bc-serve at {serve}")
    folders = ("production",) if production_only else ("production", "test")
    files = [path for folder in folders for path in sorted((layouts.resolve() / folder).glob("*.yaml"))]
    if not any(path.parent.name == "production" for path in files):
        raise SystemExit(f"layout-check: no production layout under {layouts}")
    env = {**os.environ, "HIP_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": "-1"}
    env.pop("BIGCHERRY_CONFIGS", None)
    failures, notes = [], []
    with tempfile.TemporaryDirectory(prefix="layout-check-") as empty:
        for path in files:
            label = f"{path.parent.name}/{path.stem}"
            text = path.read_text(encoding="utf-8")
            failures.extend(f"{label}: heat file {name} is not in {layouts.name}/heat" for name in missing_heat(text, layouts))
            need = min_release(text)
            if need and release_version and version(need) > version(release_version):
                said = f"{label}: needs release {need}; checked release is {release_version}"
                (failures if path.parent.name == "production" else notes).append(said)
                continue
            run = subprocess.run([str(serve), "explain", path.stem, "--configs", str(path.parent),
                                  "--model-root", empty, "--sys-root", empty],
                                 env=env, capture_output=True, text=True, timeout=300)
            said = [line for line in run.stderr.splitlines() if line.startswith("bc-serve:")]
            if run.returncode != 0 and not (said and said[-1].startswith(READ)):
                tail = run.stderr.strip().splitlines()[-4:]
                failures.append(f"{label}: exit {run.returncode}: " + " | ".join(tail or ["no message"]))
    notes.append(f"checked {len(files)} layouts")
    return failures, notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--release-version")
    parser.add_argument("--layouts", type=Path, default=Path("layouts/radiance"))
    parser.add_argument("--production-only", action="store_true")
    args = parser.parse_args(argv)
    failures, notes = check(args.release_root, args.layouts, args.release_version, args.production_only)
    for note in notes:
        print(f"layout-check: {note}")
    for failure in failures:
        print(f"layout-check: FAIL: {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
