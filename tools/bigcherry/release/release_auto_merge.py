"""Queue the bc-radiance release-please PR to merge itself once its checks pass, so that the release, its bundle and the
public fork follow without anyone acting (owner). Speed-affecting changes are gated before they reach main, not here.

It is not queued, and a queued merge is cancelled, while either holds:

- the PR carries the label ``release:hold``;
- main carries the engine's pin-transition marker: the bump is not yet recorded (``pin-release`` removes it).

The squash body is empty. Only a PR from this repository's release branch that changes nothing but the manifest and the
engine's changelog is queued.

    python -m bigcherry.release.release_auto_merge

Needs ``gh`` with GH_TOKEN, and GH_REPO outside a checkout. The token must be a user's: a merge made with the Actions token starts
no workflow, so nothing would be released.
"""
from __future__ import annotations

import json
import os
import subprocess

from ..core import engines

ENGINE = engines.RADIANCE
PACKAGE = "engines/radiance"
COMPONENT = "bc-radiance"
MARKER = f"pin-transition-{ENGINE}.json"
BRANCH = f"release-please--branches--main--components--{COMPONENT}"
HOLD = "release:hold"
FILES = frozenset({".release-please-manifest.json", f"{PACKAGE}/CHANGELOG.md"})


def decide(pr: dict, marker: bool) -> tuple[str, str]:
    """("arm" | "disarm" | "leave", why) for an open release PR."""
    queued = pr.get("autoMergeRequest") is not None
    labels = {label.get("name") for label in pr.get("labels") or []}
    files = {row.get("path") for row in pr.get("files") or []}
    reason = (f"it is labelled {HOLD}" if HOLD in labels
              else f"main carries releases/{MARKER}: a pin bump is not yet recorded (pin-release removes it)" if marker
              else f"it changes {sorted(str(path) for path in files)}, not only the manifest and changelog"
              if not files or files - FILES else "")
    if reason:
        return ("disarm" if queued else "leave"), reason
    return ("leave", "already queued") if queued else ("arm", "queued to merge when its checks pass")


def _gh(*args: str) -> str:
    result = subprocess.run(["gh", *args], capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args[:2])} failed: {(result.stderr or result.stdout).strip()[-400:]}")
    return result.stdout


def _marked(gh) -> bool:
    """Whether main carries the marker now (asked of GitHub: a checkout may be behind)."""
    return MARKER in gh("api", "repos/{owner}/{repo}/contents/releases?ref=main", "--jq", ".[].name").split()


def run(gh=_gh) -> list[str]:
    """Acts on the open release PR. Returns what was done."""
    rows = json.loads(gh("pr", "list", "--base", "main", "--head", BRANCH, "--state", "open",
                         "--json", "number,isCrossRepository,labels,files,autoMergeRequest,headRefOid"))
    done = []
    for pr in rows:
        if pr.get("isCrossRepository"):
            continue  # a fork can name its branch the same
        action, why = decide(pr, _marked(gh))
        number = str(pr["number"])
        if action == "arm":
            gh("pr", "merge", number, "--auto", "--squash", "--body", "", "--match-head-commit", pr["headRefOid"])
            # a hold or a marker that arrived while queueing found nothing queued to cancel
            now = json.loads(gh("pr", "view", number, "--json", "labels,files"))
            again, reason = decide({**now, "autoMergeRequest": {}}, _marked(gh))
            if again == "disarm":
                action, why = again, reason
        if action == "disarm":
            gh("pr", "merge", number, "--disable-auto")
        done.append(f"#{number}: {action}: {why}")
    return done


def main() -> int:
    text = "\n".join(run()) or f"no open {COMPONENT} release PR"
    print(text)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as out:
            out.write(f"### {COMPONENT} release PR\n\n{text}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
