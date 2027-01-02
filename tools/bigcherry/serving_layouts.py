"""Where the serving layouts live (layouts/radiance, RSC52) and which of them a release still packs."""
from __future__ import annotations

import tomllib
from pathlib import Path

from .core import paths

ROOT = "layouts/radiance"
FOLDERS = (f"{ROOT}/production", f"{ROOT}/test")
HEAT = f"{ROOT}/heat"
INDEX = f"{ROOT}/index.toml"
GRAPHS = f"{ROOT}/graphs.json"


def layout_files(root: Path) -> tuple[Path, ...]:
    """Every layout of a checkout, production and test, in name order. A name exists once across both folders."""
    return tuple(sorted((path for folder in FOLDERS for path in (root / folder).glob("*.yaml")), key=lambda p: p.name))


def layout_path(root: Path, name: str) -> Path:
    """The file of one layout, by name (with or without .yaml); a name nobody holds gives the test path."""
    name = name if name.endswith(".yaml") else f"{name}.yaml"
    production = root / FOLDERS[0] / name
    return production if production.is_file() else root / FOLDERS[1] / name


def packed_files(root: Path) -> tuple[Path, ...]:
    """The layouts a release bundle carries: all but the test layouts the index marks `packed = false`."""
    index = root / INDEX
    skipped = set()
    if index.is_file():
        entries = tomllib.loads(index.read_text(encoding="utf-8")).get("test", {})
        skipped = {f"{name}.yaml" for name, entry in entries.items() if entry.get("packed") is False}
    return tuple(path for path in layout_files(root) if path.name not in skipped)


def composed_list(layout: dict, archs: dict) -> list[str]:
    """The list bc-serve composes for a layout without server.kernels (serving.cpp, the engine kernel projection)."""
    ranks = layout["x-bigcherry"]["ranks"]
    cards = list(dict.fromkeys(r["arch"] for r in ranks))
    stem = lambda name: name.removesuffix(".so")  # noqa: E731
    out = [stem(archs[c]["exchange"]) for c in cards] if sum(r.get("count", 1) for r in ranks) > 1 else []
    out += [stem(p) for c in cards for p in archs[c]["engine-plugins"]]
    if layout["x-bigcherry"].get("helpers"):
        out += [stem(archs[c]["mailbox"]) for c in cards]
    return list(dict.fromkeys(out + ["libref"]))


def kernel_list(layout: dict) -> str:
    """Materialize the list for tools that read a layout without going through bc-serve."""
    import yaml

    server = layout.get("server", {})
    if "kernels" in server:
        return server["kernels"]
    archs = paths.REPO_ROOT / "engines/radiance/archs.yaml"
    return ",".join(composed_list(layout, yaml.safe_load(archs.read_text(encoding="utf-8"))["arch"]))
