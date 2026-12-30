"""Run a hosted check once per tested input tree and runtime environment."""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from ci_validation_reuse import Check, git, reusable_prior_jobs


ANCHORS = (
    ".github/**",
    "tools/**",
    "docker/**",
    "config/**",
    "conftest.py",
    "pytest.ini",
)
CORE = (
    ".github/workflows/core-offline-validation.yml",
    "engines/**",
    "layouts/**",
    "docs/reference/**",
    "docs/design/serving-manifest-v1/**",
    "docs/design/serving-manifest-v2/**",
)
PATCH = (
    ".github/workflows/patch-offline-validation.yml",
    "engines/**",
    "layouts/**",
    "tools/tests/support/**",
    "tools/tests/overlaid_llama.py",
)
CHECKS = {
    "core-units": Check("core-units", "core-offline / core-offline", "Core, radiance and bench unit suites",
                       ANCHORS + CORE + ("tools/tests/core/**", "tools/tests/radiance/**", "tools/tests/bench/**",
                                         "docs/archive/COVERAGE_AUDIT.md", "docs/evidence/2026-11-17-work-root-results/**")),
    "campaign": Check("campaign", "core-offline / core-offline", "Campaign and engine-adapter suite (card-free)",
                      ANCHORS + CORE + ("tools/tests/campaign/**",)),
    "lab": Check("lab", "core-offline / core-offline", "Lab harness suite (card-free)",
                 ANCHORS + CORE + ("tools/lab/**", "tools/tests/lab/**", "docs/evidence/**")),
    "release-unit": Check("release-unit", "offline-patch / offline-patch", "Run release orchestration tests",
                          ANCHORS + PATCH + ("tools/tests/release/**", "docs/reference/**", "docs/public/**",
                                             "docs/releases/**", "docs/design/serving-manifest-v2/**",
                                             "docs/evidence/**", "docs/planning/active/**")),
    "patch-unit": Check("patch-unit", "offline-patch / unit-tests", 'Run patch tests',
                        ANCHORS + PATCH + ("tools/tests/patch/**", "docs/evidence/**", "docs/reference/**", "docs/planning/completed/**",
                                           "docs/design/serving-manifest-v2/**",
                                           "docs/planning/*/patching-nasone-rdna-optimizations/**")),
}


def environment_identity() -> str | None:
    # This marker comes only from an actual execution. A different GitHub runner
    # image, interpreter, installed distribution or tooling binary causes a miss.
    keys = ("ImageOS", "ImageVersion", "RUNNER_ARCH")
    if any(not os.environ.get(key) for key in keys):
        return None
    tools = {}
    for name in ("ccache", "cmake", "ninja", "git", "gcc", "g++", "clang++"):
        path = shutil.which(name)
        if path is not None:
            with Path(path).open("rb") as stream:
                tools[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    data = {
        "runner": {key: os.environ[key] for key in keys},
        "python": sys.version,
        "packages": sorted((d.metadata["Name"], d.version) for d in distributions()),
        "tools": tools,
    }
    return "runner@sha256:" + hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=CHECKS)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("a check command is required")
    try:
        identity = environment_identity()
    except (OSError, ValueError, TypeError) as exc:
        identity = None
        print(f"Offline test runs without prior proof: {exc}", flush=True)
    repo = os.environ.get("GITHUB_REPOSITORY")
    context = os.environ.get("GITHUB_EVENT_NAME"), os.environ.get("GITHUB_REF")
    check = CHECKS[args.check]
    if (identity and repo == "audiagentic/bigcherry" and context == ("push", "refs/heads/main")
            and not args.fresh):
        root = Path.cwd()
        current = git(root, "rev-parse", "HEAD").decode().strip()
        proof = reusable_prior_jobs(root, repo=repo, main_commit=current,
                                    parent=os.environ.get("CI_PUSH_PARENT", ""),
                                    checks=(check,), image=identity, lane="offline:hosted")
        if check.name in proof:
            print(f"{check.name}: reused from run {proof[check.name]['run']}")
            return
    environment = dict(os.environ)
    environment.pop("GH_TOKEN", None)
    subprocess.run(command, env=environment, check=True)
    if identity:
        print(f"CI_EXECUTED_TEST {check.name} {identity.rsplit('@', 1)[-1]}", flush=True)


if __name__ == "__main__":
    main()
