"""Classify runtime changes and restrict remeasurement to the affected layouts."""
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import kernel_code_compare as code
from comparison_records import SETTINGS, digest

LLVM = Path(SETTINGS["sdk"]) / "llvm/bin"


def host_sections(path, *, separate_device=False):
    """Compare loaded sections, resolving symbol indices before ignoring HIP build IDs."""
    headers = code.run(LLVM / "llvm-readelf", "-SW", path)
    sections = {}
    with path.open("rb") as stream:
        for line in headers.splitlines():
            fields = line.partition("]")[2].split()
            if len(fields) < 10 or "A" not in fields[6]:
                continue
            name, kind, address, offset, size = fields[:5]
            if separate_device and name == ".hip_fatbin":
                continue
            if name in {".note.gnu.build-id", ".gnu.hash", ".hash",
                        ".dynsym", ".dynstr", ".rela.dyn", ".rela.plt"}:
                continue
            stream.seek(int(offset, 16))
            raw = b"" if kind == "NOBITS" else stream.read(int(size, 16))
            sections[name] = (address, size, fields[6], digest(raw))
    if not sections:
        raise ValueError("no loadable sections")
    for option in ("--dyn-syms", "--relocs", "--dynamic"):
        lines = []
        for line in code.run(LLVM / "llvm-readelf", "-W", option, path).splitlines():
            line = re.sub(r"__hip_(cuid|gpubin_handle)_[0-9a-fA-F]+", r"__hip_\1", line)
            if option == "--dyn-syms":
                line = re.sub(r"^\s*\d+:\s*", "", line)
            elif option == "--relocs":
                line = re.sub(r"^(\w+)\s+[0-9a-f]+\s+(R_)", r"\1 \2", line)
            lines.append(" ".join(line.split()))
        sections[option] = sorted(lines)
    return sections


def device_changes(left, right):
    if not left or not right:
        raise ValueError("missing device code")
    for arch in sorted({k[0] for k in left.keys() | right.keys()}):
        x, y = ({n: blobs for (card, n), blobs in side.items() if card == arch} for side in (left, right))
        changed = (x.keys() ^ y.keys()) | set(code.changed_symbols(x, y))
        if changed:
            yield arch, sorted({s.removesuffix(".kd") for s in changed})


def differences(old, new, a, b):
    host, kernels = set(), {}
    for path in sorted(a.keys() | b.keys()):
        if a.get(path) == b.get(path):
            continue
        library = "/kernels/" in path and "exchange" not in path
        name = Path(path).name.split(".so")[0]
        try:
            paths = [root / path for root in (old, new)]
            if not library:
                if host_sections(paths[0]) != host_sections(paths[1]):
                    host.add(path)
                    print("host changed", path)
                continue
            with tempfile.TemporaryDirectory() as tmp:
                copies = [shutil.copyfile(src, Path(tmp) / str(i)) for i, src in enumerate(paths)]
                device = dict(device_changes(*(code.load(str(src), LLVM) for src in copies)))
                changed = host_sections(copies[0], separate_device=True) != host_sections(copies[1], separate_device=True)
            print(path, "host changed" if changed else "host equal",
                  {arch: len(s) for arch, s in device.items()} or "device equal")
            if changed or device:
                kernels[name] = {"host": changed, "device": device}
        except (OSError, ValueError, subprocess.SubprocessError, SystemExit) as exc:
            print(path, "unknown reach", exc)
            if library:
                kernels[name] = {"unknown": True}
            else:
                host.add(path)
    return host, kernels


def launchers(values, changes):
    result = {}
    for value in values:
        pair, sep, reason = value.partition("=")
        lib, _, kernel = pair.partition(":")
        if not sep or not reason.strip() or not kernel or not changes.get(lib, {}).get("host"):
            raise ValueError(f"expected changed host library and LIBRARY:KERNEL=REASON, got {value}")
        result.setdefault(lib, {})[kernel] = reason
    return result


def graph_rows(directory, name):
    path = directory / (name + ".json") if directory else None
    if not path or not path.is_file():
        return None
    graph = json.loads(path.read_bytes())
    rows = {(d["plugin"], d["kernel"]) for op in graph["ops"] for band in op["bands"]
            if (d := band.get("device"))}
    if not rows:
        raise ValueError(f"empty graph {path}")
    return rows


def reach(changes, overrides, graphs, name):
    rows = graph_rows(graphs, name)
    known = set()
    if rows and (overrides or any(change.get("device") for change in changes.values())):
        for layout in SETTINGS["layout"]:
            known.update(graph_rows(graphs, layout) or ())
    affected = {}
    for lib, change in changes.items():
        if change.get("unknown"):
            affected[lib] = {"unknown"}
            continue
        if change["host"]:
            names = overrides.get(lib)
            if not names or rows is None or any((lib, k) in rows or (lib, k) not in known for k in names):
                affected[lib] = {"*"}
        for arch, symbols in change["device"].items():
            # An unmapped symbol may be shared by multiple launchers.
            if rows is None or any((lib, s) in rows or (lib, s) not in known for s in symbols):
                affected.setdefault(lib, set()).add(arch)
    return affected
