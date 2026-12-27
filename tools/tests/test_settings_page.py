"""RSC64: every key a layout uses has a row in the settings page, so a new key cannot arrive without its line."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs/reference/engines/radiance/SETTINGS.md"


def layout_keys() -> set[str]:
    keys: set[str] = set()
    for path in sorted((ROOT / "layouts/radiance").glob("*/*.yaml")):
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        keys.update(key for key in document if key not in ("models", "server", "x-bigcherry"))
        for model in document.get("models", {}).values():
            keys.update(model)
        keys.update(f"server.{key}" for key in document.get("server", {}))
        own = document.get("x-bigcherry", {})
        for key, value in own.items():
            if key in ("memory", "handoff", "power", "tuning"):
                keys.update(f"x-bigcherry.{key}.{name}" for name in value)
            else:
                keys.add(f"x-bigcherry.{key}")
    return keys


def documented() -> set[str]:
    """The backticked names in the first cell of every table row."""
    names: set[str] = set()
    for line in PAGE.read_text(encoding="utf-8").splitlines():
        if line.startswith("| `"):
            names.update(re.findall(r"`([^`]+)`", line.split(" | ")[0]))
    return names


def covered(key: str, names: set[str]) -> bool:
    # a model key may be written with or without its `models.<id>.` prefix; `x-bigcherry.helper.*` covers its section
    return any(name in (key, f"models.<id>.{key}") or (name.endswith(".*") and f"{key}.".startswith(name[:-1]))
               for name in names)


def test_every_layout_key_has_a_row() -> None:
    names = documented()
    missing = sorted(key for key in layout_keys() if not covered(key, names))
    assert not missing, f"add a row to {PAGE.relative_to(ROOT)} for: {missing}"


def test_every_bigcherry_row_names_a_key_of_the_schema() -> None:
    schema = (ROOT / "engines/radiance/components/serving/xbigcherry.cpp").read_text(encoding="utf-8")
    unknown = sorted(part for name in documented() if name.startswith("x-bigcherry.")
                     for part in name.split(".")[1:] if not part.startswith(("*", "<")) and f'"{part}"' not in schema)
    assert not unknown, f"not keys of x-bigcherry: {unknown}"


def test_every_bigcherry_section_key_of_the_schema_has_a_row() -> None:
    schema = (ROOT / "engines/radiance/components/serving/xbigcherry.cpp").read_text(encoding="utf-8")
    table = schema[schema.index("sections() {"):schema.index("static const auto with_limits")]
    names = documented()
    missing = []
    for section, body in re.findall(r'\{"([a-z]+)", \{((?:\{"[^{}]*\},?\s*)+)\}\}', table):
        # a section may have one row of its own for all its keys
        if f"x-bigcherry.{section}" in names:
            continue
        missing += [f"x-bigcherry.{section}.{key}" for key in re.findall(r'\{"([a-z0-9-]+)", Kind', body)
                    if not covered(f"x-bigcherry.{section}.{key}", names)]
    assert not missing, f"add a row for: {missing}"
