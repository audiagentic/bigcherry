"""Prepare a private, independently copied Hy4.1 runtime for relocation."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path


def run(*args):
    return subprocess.check_output(args, text=True).strip()


def prepare(prefix):
    """Keep bundle-relative searches and let the destination select its SDK."""
    receipt = prefix / "bigcherry-build-metadata-radiance.json"
    if prefix.is_symlink() or receipt.is_symlink() or json.loads(receipt.read_text()).get("kind") != "hy41-private":
        raise ValueError("expected an independent Hy4.1 trial prefix")
    prefix = prefix.resolve(strict=True)
    for member in sorted(prefix.rglob("*")):
        if member.is_symlink() or not member.is_file():
            continue
        with member.open("rb") as stream:
            if stream.read(4) != b"\x7fELF":
                continue
        if member.stat().st_nlink != 1 or not member.resolve().is_relative_to(prefix):
            raise ValueError(f"expected a private runtime copy: {member}")
        run("strip", "--strip-debug", member)
        paths = run("patchelf", "--print-rpath", member).split(":")
        keep = [s for s in paths if s == "$ORIGIN" or s.startswith("$ORIGIN/")]
        if keep:
            run("patchelf", "--set-rpath", ":".join(keep), member)
        elif any(paths):
            # Removing the tag alone leaves its old string in .dynstr.
            run("patchelf", "--set-rpath", "", member)
            run("patchelf", "--remove-rpath", member)
        verify(member, prefix.parent)


def verify(member, build):
    deps = run("patchelf", "--print-needed", member).splitlines()
    paths = run("patchelf", "--print-rpath", member)
    if any("/" in lib for lib in deps) or (paths and any(
        s != "$ORIGIN" and not s.startswith("$ORIGIN/") for s in paths.split(":")
    )):
        raise ValueError(f"non-relocatable library lookup in {member}")
    data = member.read_bytes()
    # Even a diagnostic example can coincide with a real card on the host.
    if re.search(rb"[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]", data):
        raise ValueError(f"PCI address in {member}")
    roots = (build, Path(__file__).resolve().parent, Path.home())
    paths = [os.fsencode(root) + b"/" for root in roots if root != Path("/")]
    for path in [*paths, b"/work/", b"/accounts/", b"/instances/", b"/home/", b"/opt/"]:
        if path in data:
            raise ValueError(f"host path in {member}: {path!r}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prefix", type=Path)
    prepare(cli.parse_args().prefix)
