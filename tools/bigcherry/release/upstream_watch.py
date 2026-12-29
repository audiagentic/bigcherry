"""A new upstream release is triaged by itself (RUM78 step 3b): one GitHub issue per version with `pin-triage --compose`.

Three actions, because the triage compiles in the build image and `gh` runs outside it:
  new     the newest upstream release past the pin that has no finished issue (prints its tag, or nothing)
  triage  writes pin-triage's report for that tag to a file (card-free)
  issue   opens the issue for the tag from that file, or rewrites one whose triage had failed
It moves no pin. A closed issue counts as done; one version never gets a second issue."""
from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from dataclasses import replace
from pathlib import Path

from . import engine_fork_sync as sync
from .engine_fork import oid
from .engine_fork_watch import gh

LABEL = "upstream-release"
FAILED = "The triage did not finish."
LIMIT = 60000  # GitHub refuses a body over 65536 characters
TAIL = 20000  # of which from the report's end, where the errors and the verdict are


def title(tag):
    return f"Radiance {tag} is out: pin triage"


def newest_past_pin(repo, pin):
    """The highest plain vX.Y.Z whose commit descends from the pinned one and is not it, or None."""
    found = {name: commit for name, commit in sync.upstream_releases(repo).items()
             if commit != pin and sync.ancestor(repo, pin, commit)}
    return max(found, key=sync.version_of).removeprefix("refs/tags/") if found else None


def existing(tag, gh):
    listed = json.loads(gh("issue", "list", "--label", LABEL, "--state", "all", "--json", "number,title,body,state",
                           "--limit", "100"))
    return next((issue for issue in listed if issue["title"] == title(tag)), None)


def wanted(tag, gh):
    """Whether the tag still needs a triage: no issue, or an open one whose triage failed."""
    issue = existing(tag, gh)
    return issue is None or (issue["state"].upper() == "OPEN" and issue["body"].startswith(FAILED))


def cut(report):
    """The report within the limit: its start and its end, whole lines, with the middle left out."""
    if len(report) <= LIMIT:
        return report
    start, end = report[:LIMIT - TAIL], report[-TAIL:]
    start = start[:start.rfind("\n")] if "\n" in start else start
    end = end[end.find("\n") + 1:] or end
    return f"{start}\n[cut: {len(report) - len(start) - len(end)} characters]\n{end}"


def body(tag, pin, report, failed):
    text = cut(report)
    head = (FAILED + " The next daily run tries again.") if failed else (
        f"Upstream released {tag}; the pin is `{pin}`. Nothing was changed. This is `pin-triage --compose`, without a "
        "card: a clean report does not show that the release runs or is correct (docs/reference/build/PIN_BUMP.md).")
    # the report quotes upstream's commit subjects: the fence is longer than any run of ~ in it, so none can end it
    fence = "~" * max([3, *(len(run) + 1 for run in re.findall("~+", text))])
    return f"{head}\n\n{fence}text\n{text}\n{fence}\n"


def write_issue(tag, text, gh):
    issue = existing(tag, gh)
    if issue is None:
        gh("label", "create", LABEL, "--force", "--description", "new upstream Radiance release (RUM78)",
           "--color", "1D76DB")
        gh("issue", "create", "--title", title(tag), "--label", LABEL, "--body", text)
        return "opened"
    if issue["state"].upper() == "OPEN" and issue["body"].startswith(FAILED):
        gh("issue", "edit", str(issue["number"]), "--body", text)
        return "updated"
    return "left"


def triage(engine, upstream, tag):
    """(report text, failed). Any failure becomes the report, so that it reaches the issue."""
    from ..core.context import ProjectContext
    from . import pin_triage

    try:
        context = replace(ProjectContext.resolve(engine=engine), upstream_repo=Path(upstream).resolve())
        context.work_root.mkdir(parents=True, exist_ok=True)
        report = pin_triage.run(engine=engine, target_ref=tag, context=context, compose=True)
        return pin_triage.format_report(report), False
    except Exception as exc:  # noqa: BLE001 - whatever stops the triage is what the reader must see
        return f"{type(exc).__name__}: {exc}", True


def pinned(engine):
    from ..core import paths

    text = (paths.REPO_ROOT / "engines" / engine / "recipes.toml").read_text(encoding="utf-8")
    return tomllib.loads(text)["pinned"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("new", "triage", "issue"))
    parser.add_argument("--engine", required=True)
    parser.add_argument("--upstream", help="full local Radiance clone (new, triage)")
    parser.add_argument("--tag", help="the release (triage, issue)")
    parser.add_argument("--report", help="the report file (triage writes it, issue reads it)")
    args = parser.parse_args(argv)
    if args.action == "new":
        pin = oid(args.upstream, "rev-parse", pinned(args.engine) + "^{commit}")
        tag = newest_past_pin(args.upstream, pin)
        print(tag if tag and wanted(tag, gh) else "")
        return 0
    if args.action == "triage":
        report, failed = triage(args.engine, args.upstream, args.tag)
        Path(args.report).write_text(json.dumps({"report": report, "failed": failed}), encoding="utf-8")
        print(report)
        return 0
    data = json.loads(Path(args.report).read_text(encoding="utf-8"))
    print(write_issue(args.tag, body(args.tag, pinned(args.engine), data["report"], data["failed"]), gh))
    return int(data["failed"])


if __name__ == "__main__":
    sys.exit(main())
