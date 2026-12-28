#!/usr/bin/env python3
"""RUM72: do an installed release's ELF files load with only the files the container image would have?

No container and no chroot: ROOT is an unpacked Ubuntu base image with the runtime packages extracted into it
(`dpkg-deb -x`), and every ELF is resolved by ROOT's own loader (`--list`) with ROOT's library folder first. A library
the loader takes from outside ROOT is one the image lacks. The exception is the SDK, which the image keeps at its
recorded absolute path (RUNPATH): the check copies what is resolved from --sdk into ROOT at that path, and counts it.

  image-loader-check.py --root ROOT --release UNPACKED_RELEASE --sdk /opt/rocm-X.Y.Z [--install /opt/radiance]

ROOT is changed: the release is copied to ROOT/<install> and the SDK files to ROOT/<sdk>. Exit 0: every file loads.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

LINE = re.compile(r"^\s*(\S+) => (.*?)(?: \(0x[0-9a-f]+\))?$")


def is_elf(path: Path) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    with path.open("rb") as f:
        head = f.read(20)
    return head[:4] == b"\x7fELF" and int.from_bytes(head[18:20], "little") == 62   # x86-64, not device code


class Image:
    def __init__(self, root: Path, sdk: Path):
        self.root, self.sdk = root.resolve(), sdk
        self.libs = self.root / "usr/lib/x86_64-linux-gnu"
        self.loader = self.libs / "ld-linux-x86-64.so.2"
        self.sdk_files: set[Path] = set()

    def inside(self, path: str) -> Path:
        return self.root / path.lstrip("/")

    def take_sdk(self, path: Path) -> None:
        """Copy one SDK file into the image at its own path, with the links that lead to it."""
        while path not in self.sdk_files:
            self.sdk_files.add(path)
            target = self.inside(str(path))
            target.parent.mkdir(parents=True, exist_ok=True)
            if path.is_symlink():
                link = os.readlink(path)
                if not target.is_symlink():
                    target.symlink_to(link)
                path = Path(os.path.normpath(path.parent / link))
            else:
                if not target.exists():
                    shutil.copy2(path, target)
                return

    def listing(self, file: Path, extra: list[Path]) -> tuple[dict[str, str], str]:
        search = ":".join(str(p) for p in [self.libs, *extra])
        done = subprocess.run([self.loader, "--inhibit-cache", "--library-path", search, "--list", file],
                              capture_output=True, text=True, env={}, timeout=60)
        found = {m.group(1): m.group(2) for m in map(LINE.match, done.stdout.splitlines()) if m}
        return found, done.stderr.strip() if done.returncode else ""

    def check(self, file: Path, extra: list[Path]) -> tuple[list[str], set[str]]:
        """(problems, libraries used as image paths) for one file."""
        found, error = self.listing(file, extra)
        problems, used = [], set()
        for name, where in found.items():
            if where == "not found":
                problems.append(f"{name}: not found")
                continue
            real = Path(where)
            if real.is_relative_to(self.root):
                used.add("/" + str(real.relative_to(self.root)))
            elif real.is_relative_to(self.sdk):
                self.take_sdk(real)
                used.add(str(real))
            else:
                problems.append(f"{name}: only on this host ({real})")
        if error:
            problems += [line.replace(str(self.root), "") for line in error.splitlines()]
        return problems, used


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--sdk", type=Path, required=True)
    ap.add_argument("--install", default="/opt/radiance")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    image = Image(a.root, a.sdk)
    installed = image.inside(a.install)
    shutil.copytree(a.release, installed, symlinks=True, dirs_exist_ok=True)
    # What the HIP runtime opens at run time and no file names as needed (upstream's rootfs stage adds it too).
    opened = [a.sdk / "lib" / "libamd_comgr.so.3"]
    for lib in opened:
        image.take_sdk(lib)
    version = a.sdk / ".info" / "version"
    image.take_sdk(version)
    files = sorted(p for p in installed.rglob("*") if is_elf(p)) + [image.inside(str(p.resolve())) for p in opened]
    files += [p for name in ("curl", "jq") if (p := image.root / "usr/bin" / name).exists()]
    sdk_lib = image.inside(str(a.sdk / "lib"))
    used_by: dict[str, int] = {}
    failures, needs_path = {}, {}
    for file in files:
        name = "/" + str(file.relative_to(image.root))
        problems, used = image.check(file, [])
        if problems:
            # Would it load with the SDK's folder on the search path (ld.so configuration in the image)?
            again, used = image.check(file, [sdk_lib])
            if again:
                failures[name] = again
            else:
                needs_path[name] = problems
        for lib in used:
            used_by[lib] = used_by.get(lib, 0) + 1
    sdk_bytes = sum(image.inside(str(p)).stat().st_size for p in image.sdk_files
                    if not image.inside(str(p)).is_symlink())
    print(f"{len(files)} ELF files: {len(files) - len(failures) - len(needs_path)} load as they are, "
          f"{len(needs_path)} only with the SDK folder on the search path, {len(failures)} do not load")
    print(f"{len(used_by)} libraries used; {len(image.sdk_files)} SDK paths, {sdk_bytes / 2**20:.0f} MiB")
    for title, group in (("DOES NOT LOAD", failures), ("NEEDS THE SDK ON THE SEARCH PATH", needs_path)):
        for name, problems in group.items():
            print(f"{title} {name}: {'; '.join(problems[:4])}")
    if a.json:
        a.json.write_text(json.dumps({"files": len(files), "failures": failures, "needs_search_path": needs_path,
                                      "libraries": used_by, "sdk": sorted(map(str, image.sdk_files))}, indent=1))
    return 1 if failures or needs_path else 0


if __name__ == "__main__":
    sys.exit(main())
