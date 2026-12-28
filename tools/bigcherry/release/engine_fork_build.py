"""Render the standalone build from the release's engine and component declarations."""

import re
from graphlib import TopologicalSorter
from pathlib import PurePosixPath
from shlex import quote

_HEADER = r"""#!/usr/bin/env bash
set -euo pipefail
usage() {
    echo "Usage: $0 --rocm DIR --out DIR [--targets LIST]   (a semicolon list; default: all, see below)" >&2
    echo "Default targets: @TARGETS@" >&2
    exit 2
}
bc=$(cd -- "$(dirname -- "$0")" && pwd -P)
src=$(dirname -- "$bc")
rocm=
out=
targets='@TARGETS@'
while (($#)); do
    [[ -n ${2:-} ]] || usage
    case "$1" in
        --rocm) rocm=$2 ;;
        --out) out=$2 ;;
        --targets) targets=$2 ;;
        *) usage ;;
    esac
    shift 2
done
[[ -n "$out" && -x "$rocm/bin/hipcc" && -n "$rocm" ]] || usage
rocm=$(cd -- "$rocm" && pwd -P)
mkdir -p -- "$out"
out=$(cd -- "$out" && pwd -P)
export ROCM_PATH="$rocm"
export PATH="$rocm/bin:$PATH"
prefix="$out/prefix"

stage() {
    local dir=$1 rel=$2 keep=${3:-} file
    local -a found=()
    if [[ -n $keep && -f "$out/$home/$rel" ]]; then
        echo "Keeping the engine build's $rel"
        return
    fi
    for file in "$dir/$home/$rel" "$dir/$rel"; do
        if [[ -f "$file" ]]; then found+=("$file"); fi
    done
    if ((${#found[@]} != 1)); then
        echo "Expected one $rel in $dir" >&2
        exit 1
    fi
    mkdir -p -- "$(dirname -- "$out/$home/$rel")"
    cp -- "${found[0]}" "$out/$home/$rel"
}
"""


def _path(value):
    p = PurePosixPath(value)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise ValueError(f"invalid build path: {value!r}")
    return quote(value)


# The publisher renders older releases too. Up to 2130.5.0 this component declares no [build]: the engine's own
# configure builds these two targets.
_ENGINE_TARGETS_BEFORE_DECLARED = {"moe-remote": ["r3_moe_worker", "libr3moe"]}


def targets(engine):
    """The GPU targets build.sh builds by default. A release without the setting keeps upstream's gfx1201."""
    found = engine.get("fork", {}).get("targets", ["gfx1201"])
    if not found or not all(re.fullmatch(r"gfx[0-9a-f]+(-[0-9]+)?(-generic)?", name) for name in found):
        raise ValueError(f"invalid GPU targets: {found!r}")
    return ";".join(found)


def render(engine, components):
    build = engine["build"]
    engine_builds = engine.get("fork", {}).get("engine-builds", [])
    lines = [
        _HEADER.replace("@TARGETS@", targets(engine)),
        "home=" + _path(build["runtime-home"]),
        "common=(-G Ninja -DBUILD_TESTING=OFF",
    ]
    for key, path in sorted(build["rocm-paths"].items()):
        lines.append("    " + quote("-D" + key + "=") + '"$rocm/"' + _path(path))
    lines += [
        ")",
        "engine=("
        + quote("-D" + build["targets-option"] + "=")
        + '"$targets" -DCMAKE_BUILD_TYPE=Release -DRAD_BUILD_TESTS=OFF -DRAD_WITH_FFMPEG=ON',
    ]
    for key, path in sorted(build["repo-paths"].items()):
        lines.append("    " + quote("-D" + key + "=") + '"$bc/"' + _path(path))
    components = {
        name: item
        for name, item in components.items()
        if not item.get("experimental", False)
    }
    # A copy an earlier run staged must not look like the engine's own.
    replaced = [o for name in engine_builds if name in components for o in components[name]["outputs"]]
    lines += [")"]
    if replaced:
        lines.append("rm -f -- " + " ".join('"$out/$home/"' + _path(o) for o in replaced))
    lines += [
        'cmake -S "$src" -B "$out" "${common[@]}" "${engine[@]}"',
        'cmake --build "$out" --target '
        + " ".join(map(quote, build["runtime-targets"])),
        'cmake --install "$out" --prefix "$prefix"',
    ]
    order = TopologicalSorter()
    for name, item in components.items():
        after = item.get("build", {}).get("after", [])
        for dependency in after:
            if dependency not in components:
                raise ValueError(f"{name} requires unavailable component {dependency}")
        order.add(name, *after)
    for name in order.static_order():
        item = components[name]
        engine_targets = (item["build"].get("engine-targets") if "build" in item
                          else _ENGINE_TARGETS_BEFORE_DECLARED.get(name))
        if engine_targets:
            lines.append('cmake --build "$out" --target ' + " ".join(map(quote, engine_targets)))
            for output in item["outputs"]:
                lines.append('test -f "$out/$home/"' + _path(output))
            continue
        directory = _path(engine["components"][name])
        lines += [
            'dir="$out/components/"' + _path(name),
            'options=("-DCMAKE_PREFIX_PATH=$prefix"',
        ]
        for key, value in sorted(item["build"]["configure"].items()):
            option = quote("-D" + key + "=")
            if value == "{engine_source}":
                option += '"$src"'
            else:
                option += quote(value.format(targets=";".join(item["targets"])))
            lines.append("    " + option)
        lines += [
            ")",
            'cmake -S "$bc/"' + directory + ' -B "$dir" "${common[@]}" "${options[@]}"',
            'cmake --build "$dir"',
        ]
        keep = " keep" if name in engine_builds else ""
        for output in item["outputs"]:
            lines.append('stage "$dir" ' + _path(output) + keep)
    lines.append('test -x "$out/"' + _path(build["binary"]))
    return "\n".join(lines) + "\n"
