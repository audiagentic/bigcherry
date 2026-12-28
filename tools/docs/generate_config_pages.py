#!/usr/bin/env python3
"""Rewrite the settings table of each layout page from the layout itself.

The pages are docs/reference/engines/radiance/models/configs/NAME.md, the layouts
layouts/radiance/{production,test}/NAME.yaml. Everything outside the table is written by hand.

Usage:
    python tools/docs/generate_config_pages.py [--check]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PAGES = "docs/reference/engines/radiance/models/configs"
HEADER = "| Key | Value |\n| --- | --- |\n"
NO_LENGTH = "not stated: the model's maximum (with YaRN where the model has it), or what the cache holds"
OMITTED = ("schema", "description", "ranks", "helpers")


def layout_file(root: Path, name: str) -> Path | None:
    files = (root / "layouts/radiance" / state / f"{name}.yaml" for state in ("production", "test"))
    return next((path for path in files if path.is_file()), None)


def text(value: object) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, dict):
        return ", ".join(f"{key} {text(item)}" for key, item in value.items())
    if isinstance(value, list):
        return ", ".join(map(str, value)) or "none"
    return str(value)


def cards(entry: dict) -> str:
    extra = [entry["placement"]] if "placement" in entry else []
    if "share" in entry:
        extra.append(f"share {entry['share']}")
    return f"{entry['arch']} x {entry['count']}" + (f" ({', '.join(extra)})" if extra else "")


def table(layout: Path) -> str:
    data = yaml.safe_load(layout.read_text(encoding="utf-8"))
    model = next(iter(data["models"].values()))
    own = data["x-bigcherry"]
    kernels = data["server"].get("kernels")
    rows = [("cards", f"`{data['cards']}`"), ("server.kernels", f"`{kernels}`" if kernels else "Composed from `archs.yaml`")]
    length_after = "tp-wire" if "tp-wire" in model else "tp"
    for key, value in model.items():
        rows.append((key, f"`{value.rsplit('/', 1)[-1] if key == 'model' else text(value)}`"))
        if key == length_after and "max-model-len" not in model:
            rows.append(("max-model-len", NO_LENGTH))
    rows.append(("x-bigcherry.ranks", f"`{', '.join(map(cards, own['ranks']))}`"))
    if own.get("helpers"):
        rows.append(("x-bigcherry.helpers", f"`{'; '.join(map(cards, own['helpers']))}`"))
    rows += [(f"x-bigcherry.{key}", f"`{text(value)}`") for key, value in own.items() if key not in OMITTED]
    return HEADER + "\n".join(f"| `{key}` | {value} |" for key, value in rows)


def updated(page: Path, layout: Path) -> str:
    old = page.read_text(encoding="utf-8")
    start = old.index(HEADER)
    return old[:start] + table(layout) + old[old.index("\n\n", start):]


def stale_pages(root: Path) -> dict[Path, str]:
    stale = {}
    for page in sorted((root / PAGES).glob("*.md")):
        layout = layout_file(root, page.stem)
        if layout is None:
            raise SystemExit(f"{page.relative_to(root)}: no layout of that name")
        new = updated(page, layout)
        if new != page.read_text(encoding="utf-8"):
            stale[page] = new
    return stale


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="report pages that differ from their layout, write nothing")
    args = parser.parse_args()
    stale = stale_pages(ROOT)
    for page, new in stale.items():
        print(page.relative_to(ROOT))
        if not args.check:
            page.write_text(new, encoding="utf-8")
    return int(args.check and bool(stale))


if __name__ == "__main__":
    sys.exit(main())
