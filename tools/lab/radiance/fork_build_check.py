"""Check a standalone build against a verified, unpacked release archive."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def verify(reference, build, sdk):
    files = json.loads((reference / "bundle.json").read_text())["files"]
    count = 0
    for name in sorted(files):
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"invalid bundle member {name}")
        executable = (
            rel.parent.as_posix()
            in {"bin", "radiance_home/bin", "radiance_home/helpers"}
            and ".so" not in rel.name
        )
        if not executable and ".so" not in rel.name:
            continue
        target = build / name.replace("runtime-prefix/", "prefix/", 1)
        if (
            not target.is_file()
            or not target.stat().st_size
            or (executable and not os.access(target, os.X_OK))
        ):
            raise ValueError(f"missing or unusable {name}")
        sections = subprocess.check_output(["readelf", "-SW", reference / name])
        if b".hip_fatbin" in sections:
            subprocess.run(
                [
                    sys.executable,
                    Path(__file__).with_name("kernel_code_compare.py"),
                    reference / name,
                    target,
                    "--sdk",
                    sdk,
                ],
                check=True,
            )
            count += 1
    if not count:
        raise ValueError("reference contains no device code")
    print(f"Device code matched in {count} files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("--sdk", type=Path, required=True)
    args = parser.parse_args()
    verify(args.reference, args.build, args.sdk)
