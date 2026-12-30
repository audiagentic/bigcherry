"""Bind reusable Radiance validation to the checkout, SDK image and lane."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

# The release-please commit changes these two bookkeeping files. Neither is
# an input to the relocated checks. Packaging and tag verification always run.
RELEASE_BOOKKEEPING = {b".release-please-manifest.json", b"engines/radiance/CHANGELOG.md"}
FORMAT = "radiance-validation-v1"


def validation_key(root: Path, *, image: str, lane: str) -> str:
    if not re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", image):
        raise ValueError("validation requires a digest-pinned build image")
    if lane != "radiance:stock:linux-radiance":
        raise ValueError(f"unsupported CI lane {lane!r}")
    tree = subprocess.check_output(["git", "-C", str(root), "ls-tree", "-rz", "--full-tree", "HEAD"])
    digest = hashlib.sha256(json.dumps([FORMAT, image, lane]).encode() + b"\0")
    for entry in tree.split(b"\0"):
        if entry and entry.partition(b"\t")[2] not in RELEASE_BOOKKEEPING:
            digest.update(entry + b"\0")
    return f"{FORMAT}-{digest.hexdigest()}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--lane", required=True)
    args = parser.parse_args()
    print(validation_key(args.root, image=args.image, lane=args.lane))


if __name__ == "__main__":
    main()
