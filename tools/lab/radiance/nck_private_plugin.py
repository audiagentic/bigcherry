"""Compile a staged Nano architecture using its original trusted Ninja build.

The private home gets one architecture. All other plugins and resources are
linked from the build. No managed file or installed architecture is changed.
"""

import argparse
import shlex
import subprocess
from pathlib import Path


def flags(build, source):
    target = source / "arch/mistrallarge5/mistrallarge5.cpp"
    commands = subprocess.check_output(
        ["ninja", "-C", build, "-t", "commands"], text=True
    )
    matches = [
        shlex.split(line)
        for line in commands.splitlines()
        if line.endswith(str(target)) and " -c " in line
    ]
    if len(matches) != 1:
        raise ValueError("need one compile command matching the patched source")
    args = matches[0]
    if Path(args[0]).name in ("bc-ccache", "ccache"):
        args = args[1:]
    if args[-1] != str(target) or "-fPIC" not in args or "-MD" not in args:
        raise ValueError("unrecognized architecture build flags")
    return args[: args.index("-MD")]


def compile_plugin(build, source, stage):
    args = flags(build, source)
    home = stage / "home"
    home.mkdir()
    (home / "architectures").mkdir()
    plugin = home / "architectures/mistrallarge5.so"
    subprocess.run(
        [
            args[0],
            f"-I{stage}",
            f"-I{build}/rad_include/arch",
            *args[1:],
            "-O2",
            "-shared",
            "-o",
            plugin,
            stage / "mistrallarge5/mistrallarge5.cpp",
        ],
        check=True,
        cwd=stage,
    )
    for entry in (build / "radiance_home").iterdir():
        if entry.name != "architectures":
            (home / entry.name).symlink_to(entry)
    return home


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "source", "stage"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print(
        compile_plugin(
            args.build.resolve(), args.source.resolve(), args.stage.resolve()
        )
    )
