"""Read-only Radiance feature discovery. Inputs are evidence, never launch settings."""

from __future__ import annotations

import os
import re
import struct
from dataclasses import asdict
from pathlib import Path

from ..core import components, engines, paths
from ..patch import registry
from .radiance_catalog import CATALOG

# Upstream abi/rad_format.h, RAD_FORMAT_VER 2. Only inspect bounded metadata.
_HEADER = struct.Struct("<II30Q")
_KV = struct.Struct("<QI4xq")
_FIELDS = {"n_expert", "n_expert_used", "mtp.n_layers", "mtp.depth", "mtp.num_hidden_layers",
           "draft.architectures", "draft.dflash_config.block_size", "dsa.topk",
           "vision_encoder.num_hidden_layers", "n_head", "n_head_kv", "n_embd"}


def inventory(engine, recipe):
    """Join existing package metadata without importing patch implementations."""
    layout = engines.load(paths.REPO_ROOT, engine)
    owners = components.load_all(paths.REPO_ROOT, engine)
    packages = registry.describe_all(engine, layout.patches_root(paths.REPO_ROOT))
    links = {}
    for feature in CATALOG:
        for token in feature.provider.split():
            links.setdefault(token, []).append(feature.feature_id)
    production = {p for name in recipe["source"][engine]["patch-sets"]
                  for p in recipe["patch-set"][name]["patches"]}
    patches = {}
    for p in packages:
        patches[p.patch_id] = {
            "features": links.get(p.patch_id.partition("_")[0], []),
            "state": p.state, "origin": p.origin, "production_recipe": p.patch_id in production,
            "experiments": sorted(k for k, v in recipe.get("experiment", {}).items()
                                  if p.patch_id in v.get("patches", [])),
            "plans": list(p.plan_ids),
        }
    return {
        "patches": patches,
        "components": {
            name: {"features": links.get(name, []), "targets": list(c.targets),
                   "built_against": c.built_against,
                   "settings": {key: {"status": s.status, "summary": s.summary, "manifest": s.manifest}
                                for key, s in c.settings.items()}}
            for name, c in owners.items() if not c.experimental
        },
        "unresolved_patch_references": sorted(
            token for token in links if re.fullmatch(r"rad[0-9]+", token)
            and not any(key.startswith(token + "_") for key in patches)
        ),
    }


def native_options(observed):
    """Project verified upstream tuning rows onto the same IDs as config review."""
    names = {}
    for feature in CATALOG:
        for control in feature.controls.split():
            if not control.startswith("x."):
                names.setdefault("--" + control.removeprefix("server."), []).append(feature.feature_id)
    return {flag: {"features": names.get(flag, []), **row} for flag, row in observed.items()}


def metadata(path: Path) -> dict:
    with path.open("rb") as stream:
        def section(offset, length, limit):
            if offset < _HEADER.size or length > limit or offset + length > size:
                raise ValueError("invalid or oversized RAD metadata section")
            stream.seek(offset)
            data = stream.read(length)
            if len(data) != length:
                raise ValueError("short RAD section")
            return data

        size = os.fstat(stream.fileno()).st_size
        raw = stream.read(_HEADER.size)
        if len(raw) != _HEADER.size:
            raise ValueError("short RAD header")
        words = _HEADER.unpack(raw)
        if words[:3] != (0x31444152, 2, size):
            raise ValueError("expected a complete RAD1 format 2 container")
        strings = section(words[8], words[9], 64 << 20)
        rows = section(words[10], words[11] * _KV.size, 4 << 20)

    def string(offset):
        end = strings.find(b"\0", offset, offset + 1024)
        if offset < 0 or end < 0:
            raise ValueError("invalid RAD string reference")
        return strings[offset:end].decode("utf-8")

    result = {"architecture": string(words[3]), "source_quant": string(words[5])}
    for key, kind, value in _KV.iter_unpack(rows):
        name = string(key)
        if name not in _FIELDS:
            continue
        if name in result or kind not in (1, 2):
            raise ValueError(f"invalid or duplicate metadata: {name}")
        val = string(value) if kind == 2 else value
        if name == "draft.architectures":
            result[name] = val
        else:
            result[name] = int(val)
    return result


def read_config(path: Path) -> dict:
    """Inspect authored scalars only. Native explain remains the admission authority."""
    import yaml

    class UniqueLoader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            result = super().construct_mapping(node, deep)
            if len(result) != len(node.value):
                raise ValueError(f"{path}: duplicate YAML key")
            return result

    try:
        doc = yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(doc, dict) or not isinstance(doc.get("models"), dict) or len(doc["models"]) != 1:
        raise ValueError(f"{path}: expected one model")
    model = next(iter(doc["models"].values()))
    if not isinstance(model, dict) or not isinstance(model.get("model"), str):
        raise ValueError(f"{path}: missing model path")
    x = doc.get("x-bigcherry", {})
    server = doc.get("server", {})
    if not isinstance(x, dict) or not isinstance(server, dict):
        raise ValueError(f"{path}: expected mappings for server and x-bigcherry")
    if any(not isinstance(k, str) for k in model):
        raise ValueError(f"{path}: expected string model keys")
    return {**model, "x": x, "server": server}


def _lookup(doc, path):
    for key in path.split("."):
        if not isinstance(doc, dict) or key not in doc:
            return None
        doc = doc[key]
    return doc


def _traits(config, meta):
    def positive(*keys):
        values = [meta[key] for key in keys if key in meta]
        return any(v > 0 for v in values) if values else None

    draft = meta.get("draft.architectures")
    return {
        "moe": positive("n_expert"),
        "sparse": positive("dsa.topk"),
        "vision": positive("vision_encoder.num_hidden_layers"),
        "mtp": positive("mtp.n_layers", "mtp.num_hidden_layers"),
        "dflash2": "dflash2" in str(draft).lower() if draft else None,
        "multi_rank": int(config["tp"]) > 1 if "tp" in config else None,
        "helpers": bool(config["x"].get("helpers")) if config else None,
    }


def _blocker(fid, cfg, meta):
    if fid == "tensor_parallel" and "tp" in cfg:
        ranks = _lookup(cfg, "x.ranks")
        if ranks and all(isinstance(r, dict) and isinstance(r.get("count"), int) for r in ranks):
            if sum(r["count"] for r in ranks) != int(cfg["tp"]):
                return "rank counts differ from TP"
    if fid == "ownership" and "tp-ownership" in cfg and "tp" in cfg:
        for part in str(cfg["tp-ownership"]).split(";"):
            key, sep, shares = part.partition("=")
            if sep and len(shares.split(",")) != int(cfg["tp"]):
                return f"{key} share count differs from TP"
    if fid == "expert_split" and "expert-split" in cfg:
        fields = str(cfg["expert-split"]).split(",")
        if all(v.isdigit() for v in fields):
            if len(fields) != int(cfg.get("tp", 1)):
                return "expert share count differs from TP"
            if "n_expert" in meta and sum(map(int, fields)) != meta["n_expert"]:
                return "expert shares do not cover the container"
    if fid == "grouped_prefill" and cfg.get("prefill-span-pass") == "step" and int(cfg.get("prefill-span", 1)) <= 1:
        return "step pass needs prefill-span above one"
    if fid == "adaptive_mtp" and cfg.get("draft-depth") == "adaptive":
        if cfg.get("draft-coupling") in (False, "off") or cfg.get("draft-window") == "adaptive":
            return "adaptive depth needs coupling and a fixed window"
    if fid == "suffix" and cfg.get("draft-suffix") in (True, "on"):
        if cfg.get("draft-window") == "adaptive" or cfg.get("draft-verify") == "block":
            return "suffix needs a fixed window and chain verification"
    if fid in ("adaptive_mtp", "suffix") and cfg.get("num-speculative-tokens") == 0:
        return "drafting disabled"
    return None


_OFF_SWITCH = {"draft_fallback": "draft-hybrid", "pipelined_prefill": "pipelined-prefill", "speculation": "num-speculative-tokens",
               "helper_combine": "x.helper.combine", "helper_prequeue": "x.handoff.prequeue", "live_moves": "x.handoff.live-moves", "suffix": "draft-suffix",
               "kv_host_tier": "x.memory.host-kv-mib", "sparse_streaming": "kv-resident"}


def explicitly_off(fid, controls):
    if fid == "power_profile":
        power = controls.get("x.power")
        return isinstance(power, dict) and power.get("profile") == "stock"
    return controls.get(_OFF_SWITCH.get(fid)) in (False, "off", "0")


def _unclassified(config):
    known = {key for f in CATALOG for key in f.controls.split()}
    # Connection details and provenance are not optimisation controls.
    known.update(("model", "server.host", "server.port", "x.schema", "x.description",
                  "x.recommended", "x.variant-of", "x.differs", "x.min-release", "x.calibration"))
    known.discard("x.power")   # the feature page lists the section; a non-stock profile still needs a look in a report

    def unknown_keys(node, prefix):
        for key, value in node.items():
            field = prefix + str(key)
            # Stock power leaves the cards' settings alone, so it controls no feature; any other profile stays unclassified.
            if field in known or (field, value) == ("x.power.profile", "stock"):
                continue
            if isinstance(value, dict):
                yield from unknown_keys(value, field + ".")
            else:
                yield field

    return sorted(unknown_keys(config, ""))


def review(name, config, meta):
    traits = _traits(config, meta)
    rows = {}
    for feature in CATALOG:
        fid = feature.feature_id
        controls = {k: v for k in feature.controls.split() if (v := _lookup(config, k)) is not None}
        requirements = feature.requires.split()
        absent = [k for k in requirements if traits[k] is False]
        unknown = [k for k in requirements if traits[k] is None]
        blocker = _blocker(fid, config, meta)
        if explicitly_off(fid, controls):
            state, reason = "disabled", "explicitly off"
        elif blocker:
            state, reason = "blocked", blocker
        elif absent:
            conflict = controls and fid not in ("tensor_parallel", "collectives")
            state, reason = ("blocked" if conflict else "inapplicable"), "requires " + ", ".join(absent)
        elif unknown:
            state, reason = "unknown", "verify " + ", ".join(unknown)
        elif feature.maturity != "implemented":
            state, reason = feature.maturity, feature.provider
        elif controls:
            state, reason = "authored", "verify admission and dispatch"
        else:
            state, reason = "review", "check defaults and provider support"
        rows[fid] = {"state": state, "reason": reason, "settings": controls}
    return {"name": name, "model": config.get("model"), "metadata": meta, "traits": traits,
            "features": rows, "unclassified": _unclassified(config)}


def report(profiles, pin):
    gaps = {}
    for profile in profiles:
        for fid, row in profile["features"].items():
            if row["state"] not in ("authored", "inapplicable"):
                key = (fid, row["state"], row["reason"])
                gaps.setdefault(key, []).append(profile["name"])
    return {"schema": 1, "recipe_pin": pin, "catalog": [asdict(f) for f in CATALOG],
            "profiles": profiles,
            "gaps": [dict(feature_id=fid, state=state, reason=reason, profiles=names)
                     for (fid, state, reason), names in sorted(gaps.items())]}
