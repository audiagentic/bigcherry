"""The readers of Gate E result lines and layout settings that both the public pages and the lab's comparison gate use."""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable

import yaml


def digest(value) -> str:
    return hashlib.sha256(value if isinstance(value, bytes) else json.dumps(value, sort_keys=True).encode()).hexdigest()


def layout_key(raw: bytes, heat: Callable[[str], bytes], equivalent: Iterable[dict] = ()) -> str:
    """The digest of a layout's settings that a measurement belongs to. ``heat`` reads the heat file a layout names;
    ``equivalent`` is comparison_gate.toml's list of settings changes recorded as not changing performance."""
    doc = yaml.safe_load(raw)
    doc["server"].pop("port", None)
    model, = doc["models"].values()
    doc["models"] = model
    x = doc["x-bigcherry"]
    for name in ("description", "variant-of", "differs", "recommended", "min-release"):
        x.pop(name, None)
    x.setdefault("power", {})["profile"] = "stock"
    handoff = x.get("handoff", {})
    if "heat" in handoff:
        handoff["heat"] = digest(heat(handoff["heat"]))
    key = digest(doc)
    for pair in equivalent:
        if key == pair["old"] and pair["reason"] and pair["pr"]:
            key = pair["new"]
    return key


def loads(line: str):
    """(load name, its figures) of every measured load in a result line."""
    for part in line.split("; "):
        match = re.match(r"(?:load (\S+)|([\w-]+) [\d-]+ s, .*?load): (.*easy1_tps=.*)", part)
        if match:
            yield match[1] or match[2], {k: float(x) for k, x in re.findall(
                r"(\w+_(?:ms_step|tok_step|tps)|mixed_first_s)=([0-9.]+)", match[3])}
