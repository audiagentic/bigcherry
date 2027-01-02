"""Declaration inputs for kernel-reach. Keep local paths out of build records."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from .. import serving_layouts


@dataclass(frozen=True)
class Layout:
    source: str
    path: Path
    model: dict
    kernels: str
    topology: dict
    ranks: tuple[str, ...]

    def ranks_for(self, card: str) -> tuple[int, ...]:
        return tuple(i for i, arch in enumerate(self.ranks) if arch == card)

    def helpers_for(self, card: str) -> tuple[dict, ...]:
        return tuple(h for h in self.topology.get("helpers", []) if h["arch"] == card)


def read_layout(path: Path, source: str) -> Layout:
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        model, = data["models"].values()
        kernels = serving_layouts.kernel_list(data)
        topology = data["x-bigcherry"]
        groups = topology["ranks"]
        if not model["model"] or not kernels.strip() or not groups:
            raise ValueError("missing model, kernel list or ranks")
        ranks = []
        for group in groups:
            count = group["count"]
            if type(count) is not int or count < 1 or not group["arch"]:
                raise ValueError("invalid rank group")
            ranks.extend([group["arch"]] * count)
        if len(ranks) != model.get("tp", 1):
            raise ValueError("rank count disagrees with tp")
        for helper in topology.get("helpers", []):
            if not helper["arch"]:
                raise ValueError("missing helper architecture")
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"{path}: cannot derive kernel needs ({exc})") from exc
    return Layout(source, path, model, kernels, topology, tuple(ranks))


def layouts(directory: Path, extra: Iterable[Path] = ()) -> list[Layout]:
    """A checkout's layouts/radiance folder (production and test; what a release packs is "shipped"), or one folder of YAML."""
    if (directory / "production").is_dir():
        packed = set(serving_layouts.packed_files(directory.parent.parent))
        found = serving_layouts.layout_files(directory.parent.parent)
        shipped, others = [p for p in found if p in packed], [p for p in found if p not in packed]
    else:
        shipped, others = sorted(directory.glob("*.yaml")), []
    result = [read_layout(path, "shipped") for path in shipped] + [read_layout(path, "candidate") for path in others]
    if not any(layout.source == "shipped" for layout in result):
        raise ValueError(f"{directory}: no shipped layouts")
    result.extend(read_layout(path, "local") for path in extra)
    return result


def declaration_digest(inputs: Iterable[Layout]) -> str:
    """CI can reproduce this digest without local layouts or model containers."""
    records = []
    for layout in inputs:
        if layout.source == "local":
            continue
        topology = {k: v for k, v in layout.topology.items()
                    if k not in {"description", "differs", "power"}}
        records.append(json.dumps([layout.source, layout.model, layout.kernels, topology],
                                  sort_keys=True, separators=(",", ":")))
    return hashlib.sha256("\n".join(sorted(records)).encode()).hexdigest()


def encoding_counts(report: str) -> dict[str, dict[str, int]]:
    """Split rad-info -v totals without assuming every expert matches expert zero."""
    from collections import Counter

    header = re.search(r"^weight directory \((\d+) entries,", report, re.MULTILINE)
    if not header:
        raise ValueError("missing weight directory")
    directory, marker, tail = report[header.end():].partition("\n  by encoding\n")
    summary, end, _ = tail.partition("\n  by what made it")
    if not marker or not end:
        raise ValueError("incomplete encoding summary")
    total = Counter()
    for row in summary.splitlines():
        if not row.strip():
            continue
        encoding, count, _ = row.split(maxsplit=2)
        if encoding in total or int(count) <= 0:
            raise ValueError("invalid encoding count")
        total[encoding] = int(count)
    if total.total() != int(header[1]) or not total:
        raise ValueError("encoding total disagrees with weight directory")

    dense = Counter()
    remaining = experts = 0
    for line in directory.splitlines():
        if line.endswith("unit: one tensor") or line.endswith("unit: one expert"):
            if remaining:
                raise ValueError("incomplete dense tensor list")
            if group := re.search(r"(\d+) expert\(s\) x (\d+) slot\(s\)", line):
                experts += int(group[1]) * int(group[2])
            elif tensors := re.search(r"(\d+) tensor\(s\)", line):
                remaining = int(tensors[1])
            else:
                raise ValueError("unknown weight group")
        elif remaining and line.startswith("      ") and len(line) > 6 and not line[6].isspace():
            _, encoding, _ = line.split(maxsplit=2)
            dense[encoding] += 1
            remaining -= 1
    if remaining or not dense <= total or dense.total() + experts != total.total():
        raise ValueError("dense and expert counts disagree with encoding summary")
    return {"dense": dict(sorted(dense.items())), "experts": dict(sorted((total - dense).items()))}


def read_encodings(info: Path, container: Path) -> dict[str, dict[str, int]]:
    """Read only the container metadata. Never persist paths or provenance strings."""
    import os
    import subprocess

    env = dict(os.environ, HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
    result = subprocess.run([str(info), "-v", str(container)], env=env, capture_output=True,
                            text=True, check=True, timeout=300)
    return encoding_counts(result.stdout)


@dataclass(frozen=True, order=True)
class Band:
    op: str
    geometry: str
    variable: str
    lo: int
    hi: int
    library: str
    kernel: str


def device_bands(lines: Iterable[str], rank: int, world: int) -> list[Band]:
    """Read the device portion of a rad-kbench graph, preserving every cut."""

    stream = iter(lines)
    header = re.search(r"^==== declared graph: .*\brank (\d+)/(\d+)\b", next(stream, ""))
    if not header or tuple(map(int, header.groups())) != (rank, world):
        raise ValueError("wrong declaration rank or world")
    selection = re.compile(r"^    (?:(\w+) <=\s*(\d+)|always)\s+->\s+(.+)")
    target = re.compile(r"([\w.]+)\s*\(([^,]+), prio ")
    bands = set()
    op = geometry = ""
    host = False
    lo = 1
    for line in stream:
        if line.startswith("---- "):
            if not bands:
                raise ValueError("empty device listing")
            return sorted(bands)
        if line.strip() and not line[0].isspace():
            op, _, geometry = line.strip().partition(" ")
            geometry = geometry.strip()
            lo, host = 1, False
        elif line.strip() == "host domain:":
            host = True
        elif not host and line.startswith("    ") and " -> " in line:
            match = selection.match(line)
            if not match or not op:
                raise ValueError(f"invalid device band: {line}")
            variable, bound, row = match.groups()
            hi = int(bound or 1)
            if hi < lo:
                raise ValueError(f"out-of-order band: {line}")
            if not row.startswith("(nothing)"):
                binding = target.match(row)
                if not binding:
                    raise ValueError(f"unknown kernel selection: {row}")
                kernel, library = binding.groups()
                bands.add(Band(op, geometry, variable or "", lo, hi, library, kernel))
            lo = hi + 1
    raise ValueError("truncated declaration")


# The native W4 lane declares these through MoeQ, outside the worker's
# direct registry calls. Keep scatter even when small prequeued requests
# supply sorted indices. See native_helper_w4_declare_test.cpp.
W4_LANE_OPS = frozenset({"moe_gemm_q", "gated_had_quant_fp8", "moe_scatter", "moe_gather"})


def helper_operations(source: str) -> list[str]:
    """Combine direct lookups and GGML layout queries with declared lane operations."""
    calls = re.findall(r'\b(?:select_row\s*\(|first_layout_row\s*\(\s*[^,]+,)\s*"([^"]+)"', source)
    if not calls:
        raise ValueError("no helper row lookups found")
    return sorted(set(calls) | W4_LANE_OPS)


def helper_needs(inputs: Iterable[Layout], encodings: dict[str, dict[str, dict[str, int]]]) -> dict:
    """Conservative worker coverage, independent of main-rank graph selections.

    Until worker-side selection is proven, keep each plugin in lookup order.
    Formats describe the container, not which plugin won a particular launch.
    """
    from .radiance_layout import load_archs

    from ..core.paths import REPO_ROOT

    worker = REPO_ROOT / "engines/radiance/components/moe-remote/moe_remote_gpu.h"
    operations = helper_operations(worker.read_text(encoding="utf-8"))
    cards = load_archs()
    groups = {}
    for layout in inputs:
        for helper in layout.topology.get("helpers", []):
            card = helper["arch"]
            if card not in cards or "helper" not in cards[card].roles:
                raise ValueError(f"unsupported helper architecture: {card}")
            experts = encodings[layout.model["model"]]["experts"]
            if not experts:
                raise ValueError(f"{layout.path}: helper layout without expert encodings")
            sources = groups.setdefault(card, {})
            sources.setdefault(layout.source, set()).update(experts)
    return {
        card: {
            "plugins": list(cards[card].plugins),
            "operations": operations,
            "retain_worker_kernels": True,
            "formats": [{"from": source, "experts": sorted(values)}
                        for source, values in sorted(sources.items())],
        }
        for card, sources in sorted(groups.items())
    }


def dense_iqr_form(encoding: str) -> tuple[int, ...] | None:
    """Translate proven dense IQR encodings to the six Rad GPU FormT parameters."""
    table = re.fullmatch(r"affine:codes=u(\d+)\[1x1\],scale=bf16\[1x128\],table=i8\{1x(\d+)\}/fwht128", encoding)
    if table and 0 < int(table[1]) <= 8 and int(table[2]) == 1 << int(table[1]):
        # kTable, bits, grid, trellis, offset, kBf16.
        return (3, int(table[1]), 0, 0, 0, 0)
    trellis = re.fullmatch(
        r"trellis:codes=u(\d+)\[1x1\],scale=f32\[1x\*\],trellis=i8\{(\d+)x1\},"
        r"trellis\.mad=u32\{2x1\},scale\.col=f32\[\*x128\]/fwht128", encoding)
    if trellis:
        states = int(trellis[2])
        if states > 1 and states.bit_count() == 1:
            # kTrellisMad uses log2(states) and kRowF32.
            return (6, int(trellis[1]), 0, states.bit_length() - 1, 0, 3)
    if ":" in encoding or "table=" in encoding or re.match(r"[ui][1-7]\*.*?/fwht", encoding):
        raise ValueError(f"unclassified dense format: {encoding}")
    return None


def inspect_dense_iqr(symbols: Iterable[str], traced: Iterable[str],
                      dense_encodings: Iterable[str]) -> dict:
    """Check the dense unit only. A trace can disprove coverage, never shrink it."""
    from collections import Counter

    built = set(symbols)
    hits = set(traced)
    missing = hits - built
    if missing:
        raise ValueError(f"traced kernels missing from library: {sorted(missing)}")
    needs = {form for enc in dense_encodings if (form := dense_iqr_form(enc))}
    counts = Counter()
    for symbol in built:
        if not re.search(r"iqr_(?:gemv|m16|m64|prefill|fused_prefill)_kernel", symbol):
            continue
        match = re.search(r"r4d_iqr_dev5FormTI((?:Lj\d+E){6})E", symbol)
        if not match:
            raise ValueError(f"unrecognized dense IQR kernel: {symbol}")
        form = tuple(map(int, re.findall(r"Lj(\d+)E", match[1])))
        if symbol in hits and form not in needs:
            raise ValueError(f"traced dense format absent from containers: {form}")
        counts[form] += 1
    if not counts or not needs:
        raise ValueError("no dense IQR forms to compare")
    if absent := needs - counts.keys():
        raise ValueError(f"required dense IQR formats missing: {sorted(absent)}")
    return {"built": sum(counts.values()), "formats": len(counts),
            "required": [{"form": list(f), "kernels": counts[f]} for f in sorted(needs)],
            "outside": sum(n for f, n in counts.items() if f not in needs)}


def collect_needs(inputs: list[Layout], info: Path, model_root: Path) -> dict:
    """Compute a conservative format union, even for rows missing from traces."""
    from .radiance_layout import load_archs

    cards = load_archs()
    tables = {model: read_encodings(info, model_root / model)
              for model in sorted({layout.model["model"] for layout in inputs})}
    engines = {}
    for layout in inputs:
        table = tables[layout.model["model"]]
        for card in set(layout.ranks):
            entry = engines.setdefault(card, {})
            kernels = {name.strip() for name in layout.kernels.split(",")}
            for plugin in cards[card].plugins:
                library = plugin.removesuffix(".so")
                if library not in kernels:
                    continue
                sources = entry.setdefault(library, {})
                group = sources.setdefault(layout.source, {"dense": set(), "experts": set()})
                for unit in group:
                    group[unit].update(table[unit])
    for card in engines.values():
        for library, sources in card.items():
            card[library] = [
                {"from": source, "dense": sorted(group["dense"]), "experts": sorted(group["experts"]),
                 "dense_iqr": sorted({form for value in group["dense"] if (form := dense_iqr_form(value))})}
                for source, group in sorted(sources.items())
            ]
    payload = json.dumps(sorted(json.dumps(t, sort_keys=True) for t in tables.values()))
    return {"declarations": declaration_digest(inputs),
            "encodings": hashlib.sha256(payload.encode()).hexdigest(),
            "engines": engines, "helpers": helper_needs(inputs, tables)}


def trace_symbols(files: Iterable[Path], library: str) -> set[str]:
    """Read saved recorder output, never call a launcher in the analysis process."""
    hits = set()
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            owner, kernel, tags = line.split("\t")
            if not kernel or not tags.isdecimal():
                raise ValueError(f"invalid recorder row in {path}")
            if owner == library:
                hits.add(kernel)
    if not hits:
        raise ValueError(f"no trace evidence for {library}")
    return hits
