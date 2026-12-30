"""Resolve Radiance validation already executed by a trusted identical check."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from check_catalog import COMPONENTS, DRIVER, PARALLEL
from ci_validation_reuse import git, reusable_prior_jobs, reusable_release_checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fresh", "main", "release", "pull-request"), required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--lane", required=True)
    parser.add_argument("--parent", default="")
    args = parser.parse_args()
    repository = os.environ["GITHUB_REPOSITORY"]
    root = Path.cwd()
    proof = {}
    checks = (*PARALLEL, DRIVER, COMPONENTS)

    if repository == "audiagentic/bigcherry" and args.mode != "fresh":
        commit = git(root, "rev-parse", "HEAD").decode().strip()
        if args.mode == "main":
            proof = reusable_prior_jobs(root, repo=repository, main_commit=commit, parent=args.parent,
                                        checks=checks, image=args.image, lane=args.lane)
            missing = tuple(check for check in checks if check.name not in proof)
            if missing:
                proof.update(reusable_release_checks(root, repo=repository, commit=commit, checks=missing,
                                                     image=args.image, lane=args.lane))
        else:
            proof = reusable_release_checks(root, repo=repository, commit=commit, checks=checks,
                                            image=args.image, lane=args.lane)

    remaining = [check.name for check in PARALLEL if check.name not in proof]
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        print(f"parallel={json.dumps(remaining, separators=(',', ':'))}", file=output)
        print(f"driver={str(DRIVER.name not in proof).lower()}", file=output)
        print(f"payload={json.dumps(proof.get(COMPONENTS.name, {}), separators=(',', ':'))}", file=output)
    for check in checks:
        if check.name in proof:
            existing = proof[check.name]
            suffix = " if the runtime seals match" if check == COMPONENTS else ""
            print(f"{check.name}: prior successful run {existing['run']}{suffix}")
        else:
            print(f"{check.name}: execute, no exact proof")


if __name__ == "__main__":
    main()
