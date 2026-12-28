"""KSR11 step 3: a test home for one experimental kernel library, and the proof of which row a test run uses.

The engine takes the first library of the list that has a matching row, so a test run differs from production only in
its kernel list. ``prepare`` builds a complete runtime home holding the experimental library; ``compare`` reads two
declared graphs (``rad-kbench --graph``), one with the production list and one with the library in front, and refuses
the run when anything but the named rows changed.
"""
from __future__ import annotations

import difflib
import os
import re
import shlex
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .. import serving_layouts
from .radiance_kernel_reach import Band, device_bands


class ExperimentError(ValueError):
    pass


@dataclass(frozen=True)
class Instance:
    op: str
    geometry: str
    bands: tuple[Band, ...]
    host: tuple[Band, ...]
    weights: tuple[str, ...]


@dataclass(frozen=True)
class Graph:
    rank: int
    world: int
    instances: tuple[Instance, ...]
    forms: dict[str, str]   # weight name -> the stored form the selected kernel asked for


_HOST_LIBRARIES = ("libref", "libavx")
_HEADER = re.compile(r"^==== declared graph: .*\brank (\d+)/(\d+)\b")
_WEIGHT = re.compile(r"^  (\S+)\s.*?\s+-?\d+\s+-?\d+\s+-?\d+\s+-?\d+\s+(.+?)\s*$")


def read_graph(text: str) -> Graph:
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if _HEADER.match(line)), None)
    if start is None:
        raise ExperimentError("no declared graph in the listing")
    header = lines[start]
    rank, world = map(int, _HEADER.match(header).groups())
    blocks: list[list[str]] = []
    end = None
    for i in range(start + 1, len(lines)):
        line = lines[i]
        if line.startswith("---- "):
            end = i
            break
        if line.strip() and not line[0].isspace():
            blocks.append([line])
        elif blocks:
            blocks[-1].append(line)
    if end is None or not lines[end].startswith("---- weights:"):
        raise ExperimentError("truncated declared graph")

    instances = []
    for block in blocks:
        op, _, geometry = block[0].strip().partition(" ")
        device, host, table = [], [], None
        for line in block[1:]:
            if line.startswith("      "):
                break
            if line.strip() == "host domain:":
                table = host
            else:
                (device if table is None else table).append(line)
        # An op with no device row prints its host table unlabelled (rad_graph.cpp).
        selected = [line for line in device if " -> " in line and "(nothing)" not in line]
        if table is None and selected and all(any(f"({lib}," in line for lib in _HOST_LIBRARIES) for line in selected):
            device, host = [], device
        bands, host_bands = (
            tuple(device_bands([header, block[0], *lines, "---- "], rank, world))
            if any(" -> " in line and "(nothing)" not in line for line in lines) else ()
            for lines in (device, host))
        weights = tuple(name for line in block if line.startswith("      weights ")
                        for name in line.split(None, 1)[1].split(", "))
        instances.append(Instance(op, geometry.strip(), bands, host_bands, weights))

    forms = {}
    for line in lines[end + 2:]:   # the line after the section title names the columns
        if not line.strip() or line.startswith("---- "):
            break
        row = _WEIGHT.match(line)
        if not row:
            raise ExperimentError(f"unknown weight line: {line}")
        forms[row[1]] = row[2]
    return Graph(rank, world, tuple(instances), forms)


def read_graphs(text: str) -> list[Graph]:
    """Every declared graph in a listing: ``radiance`` prints one per rank, ``rad-kbench --graph`` one."""
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if _HEADER.match(line)]
    if not starts:
        raise ExperimentError("no declared graph in the listing")
    return [read_graph("\n".join(lines[i:j])) for i, j in zip(starts, [*starts[1:], len(lines)])]


def engine_cards(build: Path, layout: Path, model_root: Path) -> list[str]:
    """The PCI addresses of the layout's engine cards in rank order, as ``bc-serve explain`` admits them (no card is used).

    The engine drops ``cards:`` when it only lists its graph, and the listing has no remote experts, so a layout with
    helpers is refused.
    """
    from . import radiance_inventory

    explained = radiance_inventory._run(build / "radiance_home" / "bin" / "bc-serve", [
        "explain", layout.stem, "--native-config", str(layout), "--model-root", str(model_root),
        "--engine-binary", str(build / "bin" / "radiance"), "--json"])
    try:
        cards, helpers = explained["values"]["layout"]["engine_cards"], explained["values"]["layout"]["helper_cards"]
    except (KeyError, TypeError) as exc:
        raise ExperimentError(f"bc-serve explain lacks the structured field {exc}") from exc
    if helpers:
        raise ExperimentError(f"{layout.name} has helper cards: the engine alone would list a graph without remote "
                              "experts, which is not what the layout runs")
    if not cards:
        raise ExperimentError(f"bc-serve explain names no engine card for {layout.name}")
    return list(cards)


def write_configs(layout: Path, library: str, model_root: Path, out: Path,
                  cards: list[str]) -> tuple[dict[str, Path], dict[str, str]]:
    """``before.yaml`` and ``after.yaml``, the layout with ``debug-graph`` on and its cards by address, the second with
    the library first; and the environment a managed start would give the engine for this layout."""
    import yaml

    library = Path(library).name.removesuffix(".so")
    data = yaml.safe_load(layout.read_text(encoding="utf-8"))
    kernels = serving_layouts.kernel_list(data)
    for model in data["models"].values():
        model["debug-graph"] = True
        model["rank-devices"] = ",".join(cards)
        for key, value in model.items():
            if isinstance(value, str) and value.endswith(".rad"):
                model[key] = str(model_root.resolve() / value)
    pin = ((data.get("x-bigcherry") or {}).get("tuning") or {}).get("tune-pin")
    out.mkdir(parents=True, exist_ok=True)
    result = {}
    for arm, listed in (("before", kernels), ("after", f"{library},{kernels}")):
        data["server"]["kernels"] = listed
        result[arm] = out / f"{arm}.yaml"
        result[arm].write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return result, {"RADIANCE_TUNE": pin} if pin else {}


def _owners(bands: tuple[Band, ...]) -> dict[str, list[Band]]:
    result: dict[str, list[Band]] = {}
    for band in bands:
        result.setdefault(band.variable, []).append(band)
    return result


def _changed_ranges(before: tuple[Band, ...], after: tuple[Band, ...]):
    """Every size range whose row differs, as (variable, lo, hi, old, new); old and new are (library, kernel) or None."""
    a, b = _owners(before), _owners(after)
    for variable in sorted({*a, *b}):
        both = [*a.get(variable, []), *b.get(variable, [])]
        points = sorted({p for band in both for p in (band.lo, band.hi + 1)})
        for lo, end in zip(points, points[1:]):
            old, new = (next(((x.library, x.kernel) for x in side.get(variable, []) if x.lo <= lo <= x.hi), None)
                        for side in (a, b))
            if old != new:
                yield variable, lo, end - 1, old, new


def compare(before: Graph, after: Graph, library: str, rows: Iterable[str], new_operations: Iterable[str] = ()) -> list[str]:
    """The changes of one rank, one line each. Raises when anything but the named rows of ``library`` changed."""
    library = Path(library).name.removesuffix(".so")
    rows, new_operations = set(rows), set(new_operations)
    if (before.rank, before.world) != (after.rank, after.world):
        raise ExperimentError("the two listings are of different ranks")
    if any(band.library == library for instance in before.instances for band in instance.bands):
        raise ExperimentError(f"the listing without {library} already selects its rows")

    def named(owner):
        return owner is not None and owner[0] == library and owner[1] in rows

    keys = [[(x.op, x.geometry) for x in graph.instances] for graph in (before, after)]
    pairs, changes, replaced = [], [], set()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, *keys, autojunk=False).get_opcodes():
        if tag == "equal":
            pairs += zip(before.instances[i1:i2], after.instances[j1:j2])
            continue
        added = after.instances[j1:j2]
        if not added or any(x.op not in new_operations or not x.bands or
                            not all(named((b.library, b.kernel)) for b in x.bands) for x in added):
            what = ", ".join(sorted({x.op for x in [*before.instances[i1:i2], *added]}))
            raise ExperimentError(f"rank {before.rank}: the operations of the two graphs differ ({what})")
        for x in before.instances[i1:i2]:
            changes.append(f"replaced  {x.op}  {x.geometry}")
            replaced.update(x.weights)
        for x in added:
            changes.append(f"added     {x.op}  {x.geometry}")
            replaced.update(x.weights)

    moved: set[str] = set(replaced)   # weights whose reader now runs a named row
    for old_instance, new_instance in pairs:
        if any(_changed_ranges(old_instance.host, new_instance.host)):
            raise ExperimentError(f"rank {before.rank}: the host rows of {new_instance.op}  {new_instance.geometry} changed")
        for variable, lo, hi, old, new in _changed_ranges(old_instance.bands, new_instance.bands):
            line = (f"{new_instance.op}  {new_instance.geometry}  {variable or 'always'} {lo}..{hi}  "
                    f"{_name(old)} -> {_name(new)}")
            if not named(new):
                raise ExperimentError(f"rank {before.rank}: a band changed to another row: {line}")
            changes.append(line)
            moved.update(new_instance.weights)

    forms = sorted(w for w in {*before.forms, *after.forms} if before.forms.get(w) != after.forms.get(w))
    for weight in forms:
        if weight not in moved:
            raise ExperimentError(f"rank {before.rank}: the stored form of {weight} changed, and no op that runs "
                                  "a named row reads it")
    changes += [f"stored    {w}  {before.forms.get(w)} -> {after.forms.get(w)}" for w in forms]
    return changes


def require_selected(graphs: Iterable[Graph], library: str, rows: Iterable[str]) -> None:
    """Every named row must run on at least one rank."""
    library = Path(library).name.removesuffix(".so")
    selected = {band.kernel for graph in graphs for instance in graph.instances for band in instance.bands
                if band.library == library}
    if missing := sorted(set(rows) - selected):
        raise ExperimentError(f"no rank selects {', '.join(missing)}")


def _name(owner) -> str:
    return "(nothing)" if owner is None else f"{owner[1]} ({owner[0]})"


def prepare(build: Path, library: str, out: Path, helper_card: str | None = None) -> dict[str, Path]:
    """One test home per arm: ``{"both": DIR}``, or for a helper card ``{"before": DIR/before, "after": DIR/after}``."""
    build, out = build.resolve(), out.resolve()
    name = Path(library).name.removesuffix(".so") + ".so"
    home = build / "radiance_home"
    candidate = build / "experimental_home" / "kernels" / name
    for path in (build / "bin" / "radiance", home / "bin" / "bc-serve", candidate):
        if not path.is_file():
            raise ExperimentError(f"the build has no {path.relative_to(build)}")
    if (home / "kernels" / name).exists():
        raise ExperimentError(f"{name} is in the build's runtime home")
    if out == build or build in out.parents:
        raise ExperimentError("the test home must be outside the build")
    if out.exists() and any(out.iterdir()):
        raise ExperimentError(f"{out} is not empty")

    homes = {"before": out / "before", "after": out / "after"} if helper_card else {"both": out}
    for arm, root in homes.items():
        _mirror(home, root / "radiance_home", copy={Path("bin/bc-serve")})
        (root / "bin").mkdir(parents=True)
        shutil.copy2(build / "bin" / "radiance", root / "bin" / "radiance")
        (root / "radiance_home" / "kernels" / name).symlink_to(candidate)
        if helper_card and arm == "after":
            _list_first(root / "radiance_home" / "data" / "archs.yaml", helper_card, name)
    return homes


def describe(arm: str, home: Path) -> str:
    return f"{arm}: RADIANCE_HOME={home / 'radiance_home'}  engine={home / 'bin' / 'radiance'}"


def listing_command(home: Path, config: Path, listing: Path, environment: dict[str, str]) -> str:
    settings = {**environment, "RADIANCE_HOME": str(home / "radiance_home")}
    words = [f"{name}={shlex.quote(value)}" for name, value in settings.items()]
    words += [shlex.quote(word) for word in (str(home / "bin" / "radiance"), "--config", str(config))]
    return " ".join(words) + f" > {shlex.quote(str(listing))}"


def _mirror(source: Path, target: Path, copy: set[Path]) -> None:
    for root, directories, files in os.walk(source):
        relative = Path(root).relative_to(source)
        (target / relative).mkdir(parents=True, exist_ok=True)
        links = [d for d in directories if (Path(root) / d).is_symlink()]
        for name in [*files, *links]:
            path = Path(root) / name
            if relative / name in copy:
                shutil.copy2(path, target / relative / name)
            else:
                (target / relative / name).symlink_to(path.resolve())


def _list_first(path: Path, card: str, name: str) -> None:
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if card not in data.get("arch", {}):
        raise ExperimentError(f"archs.yaml has no card type {card}")
    data["arch"][card]["plugins"].insert(0, name)
    path.unlink()   # a link into the build, never written through
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
