"""Declaration inputs for kernel-reach. Keep local paths out of build records."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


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
        kernels = data["server"]["kernels"]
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
    result = []
    for root, source in ((directory, "shipped"), (directory / "candidates", "candidate")):
        for path in sorted(root.glob("*.yaml")):
            result.append(read_layout(path, source))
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
