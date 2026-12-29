"""Queue the bc-radiance release-please PR to merge itself once its checks pass, so that the release, its bundle and the
public fork follow without anyone acting (owner). Speed-affecting changes are gated before they reach main, not here.

It is not queued, and a queued merge is cancelled, while either holds:

- the PR carries the label ``release:hold``;
- main carries the engine's pin-transition marker: the bump is not yet recorded (``pin-release`` removes it).

The squash body is empty. Only a PR from this repository's release branch that changes nothing but the manifest and the
engine's changelog is queued.

    python -m bigcherry.release.release_auto_merge [repo-root]

Needs ``gh`` with GH_TOKEN and GITHUB_REPOSITORY. The token must be a user's: a merge made with the Actions token starts
no workflow, so nothing would be released.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from .. import pin_transition
from ..core import engines

ENGINE = engines.RADIANCE
PACKAGE = "engines/radiance"
COMPONENT = "bc-radiance"
BRANCH = f"release-please--branches--main--components--{COMPONENT}"
HOLD = "release:hold"
FILES = frozenset({".release-please-manifest.json", f"{PACKAGE}/CHANGELOG.md"})


def decide(pr: dict, marker: bool) -> tuple[str, str]:
    """("arm" | "disarm" | "leave", why) for an open release PR."""
    queued = pr.get("autoMergeRequest") is not None
    labels = {label.get("name") for label in pr.get("labels") or []}
    files = {row.get("path") for row in pr.get("files") or []}
    reason = (f"it is labelled {HOLD}" if HOLD in labels
              else "a pin bump is not yet recorded on main" if marker
              else f"it changes unexpected files: {sorted(str(path) for path in files - FILES)}" if files - FILES
              else "")
    if reason:
        return ("disarm" if queued else "leave"), reason
    return ("leave", "already queued") if queued else ("arm", "queued to merge when its checks pass")


def _gh(*args: str) -> str:
    result = subprocess.run(["gh", *args], capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args[:2])} failed: {(result.stderr or result.stdout).strip()[-400:]}")
    return result.stdout


def run(repo_root: Path, gh=_gh) -> list[str]:
    """Acts on the open release PR; ``repo_root`` is a checkout of current main. Returns what was done."""
    rows = json.loads(gh("pr", "list", "--base", "main", "--head", BRANCH, "--state", "open",
                         "--json", "number,isCrossRepository,labels,files,autoMergeRequest,headRefOid"))
    marker = pin_transition.marker_path(ENGINE, repo_root).exists()
    done = []
    for pr in rows:
        if pr.get("isCrossRepository"):
            continue  # a fork can name its branch the same
        action, why = decide(pr, marker)
        number = str(pr["number"])
        if action == "arm":
            gh("pr", "merge", number, "--auto", "--squash", "--body", "", "--match-head-commit", pr["headRefOid"])
        elif action == "disarm":
            gh("pr", "merge", number, "--disable-auto")
        done.append(f"#{number}: {action}: {why}")
    return done


if __name__ == "__main__":
    print("\n".join(run(Path(sys.argv[1] if len(sys.argv) > 1 else "."))) or f"no open {COMPONENT} release PR")
