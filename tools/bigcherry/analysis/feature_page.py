"""The feature page, made from the catalogue, the shipped layouts and the proof records. Nothing in it is typed by hand."""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import yaml

from ..core.paths import REPO_ROOT
from .radiance_catalog import CATALOG, DETAILS, LIMITS, TEXT
from .radiance_features import _lookup, explicitly_off, read_config

PAGE = Path("docs/reference/engines/radiance/BIGCHERRY_FEATURES.md")
PROOFS = Path("docs/reference/engines/radiance/feature-proofs.json")
# Kernel detail has its own page beside the main one.
KERNEL_PAGE = PAGE.with_name("BIGCHERRY_KERNELS.md")
POWER = Path("docs/reference/engines/radiance/power-summary.json")
TAGS = "https://github.com/audiagentic/bigcherry/releases/tag/"
# A layout names its heat file in the layouts folder, which neither a release nor the public fork carries.
OWN_HEAT = "/path/to/your-model.hot-first"
HEAT_NOTE = ("No heat file is shipped: name your own. With `x-bigcherry.handoff.learned-placement: on`, bc-serve writes a "
             "ranking from your own use as `<store>.hot-first`, which a later start can name.")


def layouts(files) -> list[tuple[str, str, dict, bool]]:
    """(layout, model, config, is production) of every shipped layout."""
    out = []
    for path in files:
        model = next(iter(yaml.safe_load(path.read_text(encoding="utf-8"))["models"]))
        out.append((path.stem, model, read_config(path), path.parent.name == "production"))
    return out


def settings(feature, config: dict) -> dict:
    """The keys of one layout that turn this feature on, or nothing."""
    found = {k: v for k in feature.controls.split() if (v := _lookup(config, k)) is not None}
    needs = feature.requires.split()
    if explicitly_off(feature.feature_id, found):
        return {}
    if "multi_rank" in needs and int(config.get("tp", 1)) <= 1:
        return {}
    if "helpers" in needs and not config["x"].get("helpers"):
        return {}
    return found


def shareable(value):
    """A value a reader can use: a path into the layouts folder becomes a placeholder of their own."""
    return OWN_HEAT if isinstance(value, str) and value.startswith("@layouts/") else value


def example(model: str, found: dict) -> str:
    """The YAML fragment that states `found`, in the sections a config file has."""
    doc: dict = {}
    for key, value in found.items():
        parts = key.split(".")
        if parts[0] == "x":
            parts[0] = "x-bigcherry"
        elif parts[0] != "server":
            parts = ["models", model, *parts]
        node = doc
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = shareable(value)
    return yaml.safe_dump(doc, sort_keys=False, default_flow_style=None, width=110).rstrip()


def named(release: str) -> str:
    """A release by its number. A build that is no release has no name a reader could use."""
    return release.removeprefix("bc-radiance-") if release.startswith("bc-radiance-") else "test build"


def word(proofs: list[dict], feature_id: str, model: str, used: bool = True) -> tuple[str, str]:
    """(test, measured) of one feature on one model, from its records. Never chosen by hand.

    `used` says whether a shipped layout turns the feature on; without a record it decides what the cell says.
    """
    mine = [p for p in proofs if p["feature_id"] == feature_id and p["model"] == model]
    if not mine:
        return ("no recorded test yet" if used else "not used"), ""
    newest = mine[-1]
    if newest["answer"] == "does_not_apply":
        return "does not apply: " + newest["reason"], ""
    if newest["answer"] == "ignored":
        return "not supported", ""
    if newest["answer"] not in ("acted", "observed"):
        return "not proven", ""
    def link(proof):
        label = named(proof["release"])
        return f"[{label}]({proof['evidence']})" if proof.get("evidence") else label

    links, seen = [], set()
    for proof in reversed(mine):
        if proof["answer"] not in ("acted", "observed") or (proof["release"], proof.get("evidence")) in seen:
            continue
        seen.add((proof["release"], proof.get("evidence")))
        links.append(link(proof))
    source = next((p for p in reversed(mine) if p.get("measurement") and p["answer"] in ("acted", "observed")), None)
    measured = source["measurement"] if source else ""
    # with several tests the figure names its own, which need not be the newest or among those listed
    if source and len(links) > 1:
        measured += f" ({link(source)})"
    return ("" if used else "not used today; ") + ", ".join(links[:3]), measured


def power_table(rows: list[dict], public: bool) -> list[str]:
    """Stock against efficient power for each model, from the data file."""
    def test(row):
        if not row.get("evidence"):
            return "-"
        label = named(row["release"])
        if not public:
            return f"[{label}]({row['evidence']})"
        return f"[{label}]({TAGS}{row['release']})" if row["release"].startswith("bc-radiance-") else label

    return ["Efficient power against stock, decode unless said:", "",
            "| Model | Speed | Board watts | Test |", "|---|---|---|---|",
            *(f"| {row['model']} | {row['speed']} | {row['watts']} | {test(row)} |" for row in rows), ""]


GROUPS = ("Splitting across cards", "Without P2P", "Experts and helpers", "Cache and sessions",
          "Drafting", "Serving and operations", "Kernels")
COMPONENTS = REPO_ROOT / "engines/radiance/components"


def formats():
    contract = tomllib.loads((COMPONENTS / "serving/contract/serving.toml").read_text())
    names, = [f["values"] for f in contract["field"] if f.get("radiance_option") == "--kv-cache-dtype"]
    types = {"bf16": ("BF16", "BF16"), "fp8": ("FP8", "FP8"), "bf16_i8": ("BF16", "INT8"),
             "i8": ("INT8", "INT8")}
    return ["### Managed KV formats", "", "Model and kernel support can narrow these choices.", "",
            "| `kv-cache-dtype` | Keys | Values |", "|---|---|---|",
            *(f"| `{key}` | {types[key][0]} | {types[key][1]} |" for key in names), ""]


def registered_rows(name, source):
    """Read both standalone descriptors and entries in descriptor arrays."""
    # Restrict matches to kernel descriptors. Other arrays list names for chaining.
    tables = re.findall(r'\bRadKernelInfo\s+\w+\s*(?:\[\d*\])?\s*=\s*(\{.*?\})\s*;', source, re.S)
    rows = re.findall(r'\{\s*"([^"]+)",\s*"([^"]+)",\s*"\w+"', "\n".join(tables))
    if not rows:
        raise ValueError(f"Missing kernel registrations in {name}")
    for row, op in rows:
        if name == "libr4d-bc" and row == "moe_gemm_w4a8":
            # The registered GEMV copies this base descriptor and replaces its name.
            gemv = (COMPONENTS / name / "w4_gemv_row.hip").read_text()
            row, = re.findall(r'info\.name\s*=\s*"([^"]+)"', gemv)
        yield row, op


def libraries():
    cards = {"gfx1030": "RX 6900 XT", "gfx1100": "RX 7900 XTX", "gfx1201": "R9700"}
    roles = {
        "libexchange": "Gather and reduce through host memory, including fused writes",
        "libr3moe": "Publish expert work, merge results and monitor helper mailboxes",
        "libr2d-bc": "Quantise activations, multiply expert weights and gather results",
        "libr3d-bc": "Prompt and decode attention, dense and expert products, KV stores and vision",
        "libr4d-bc": "Packed global and sliding attention, activation quantisation and expert products",
        "libr2d-exp": "Experimental MXFP4 and IQR expert products",
        "libr3d-exp": "Experimental attention and projection variants",
    }
    lines = ["### BigCherry kernel libraries", "",
             "These complement upstream libraries. A registered operation may only run for certain shapes.", "",
             "| Library | Card | Work |", "|---|---|---|"]
    for name, role in roles.items():
        folder = COMPONENTS / name
        manifest = tomllib.loads((folder / "component.toml").read_text())
        for output in manifest["outputs"]:
            arch, = [t for t in manifest["targets"]
                     if len(manifest["targets"]) == 1 or t.startswith("gfx11") == ("_gfx11" in output)]
            kind = " (lab only)" if manifest.get("experimental") else ""
            lines.append(f"| `{Path(output).name}`{kind} | {cards[arch]} | {role} |")
    operations = {
        "all_gather": "Gather each card’s shard on every card",
        "all_reduce": "Sum contributions and distribute the result",
        "ar_rmsnorm_had_quant_i8g": "Reduce, normalise, rotate and quantise",
        "ar_hc_write": "Reduce and write the gated residual",
        "ar_gather_hc_write": "Gather expert outputs, reduce and write the residual",
        "gemm_nt_q": "Multiply activations by transposed quantised weights",
        "qkv_norm_rope_kv_store": "Normalise queries and keys, apply rotary positions and store packed keys and values",
        "moe_gemm_q": "Multiply quantised expert weights by activations",
        "moe_gather": "Combine routed expert outputs",
        "gated_had_quant_fp8": "Gate, rotate and quantise activations to FP8",
        "attn_paged": "Read paged keys and values for attention",
    }
    lines += ["", "Selected kernel rows from the registration tables", "",
              "| Library | Row | Work |", "|---|---|---|"]
    for name, path in (("libexchange", "kernel-shared/exchange/collectives_rows.cpp"),
                       ("libr2d-bc", "libr2d-bc/extra_rows.cpp"), ("libr4d-bc", "libr4d-bc/extra_rows.cpp")):
        source = (COMPONENTS / path).read_text()
        for row, op in registered_rows(name, source):
            if op not in operations:
                raise ValueError(f"Unknown kernel operation {op!r} in {path} for row {row!r}. Add a description.")
            lines.append(f"| `{name}` | `{row}` | {operations[op]} |")
    mailbox = (COMPONENTS / "libr3moe/moe_mailbox_ops.hip").read_text()
    for block in mailbox.split("x.name = ")[1:]:
        name = block.split('"')[1]
        work = re.search(r'x\.computes = "([^"]+)"', block)
        if not work:
            raise ValueError(f"Missing operation description for {name}")
        lines.append(f"| `libr3moe` | `{name}` | {work[1]} |")
    source = (COMPONENTS / "libr3d-bc/registry.cpp").read_text()
    families = re.findall(r"^int bc_(\w+)_row_count\(", source, re.M)
    if not families:
        raise ValueError("Missing RX 7900 XTX registry families")
    descriptions = {
        "i8a8": "INT8 matrix products", "moe_iqr": "rotated expert weights",
        "moe_w4i8": "4-bit experts with INT8 activations", "attn_prefill": "prompt attention",
        "attn_h128_gqa8": "grouped attention with eight queries per key",
        "attn_h128_gqa16": "grouped attention with sixteen queries per key",
        "quant_vit": "vision quantisation", "kv_store": "KV writes", "moe_bf16": "BF16 expert products",
        "fused_quant": "fused quantisation", "dense_gdn": "recurrent state updates",
        "hc": "hyper-connections", "attn_decode": "decode attention", "moe_helper": "expert helpers",
        "wfmt": "weight formats", "w4_gemv": "4-bit matrix-vector products", "packed": "packed KV attention",
    }
    lines += ["", "RX 7900 XTX registration tables in `libr3d-bc` cover "
              + ", ".join(descriptions[label] for label in families) + "."]
    return lines + [""]


def render(files, proofs: list[dict], *, public: bool = False, kernels: bool = False,
           power: list[dict] | None = None) -> str:
    """The main page, or with `kernels` the kernel page. Public pages link to releases because the evidence paths
    belong to the development tree; a test of a build that is no release has no link there."""
    if public:
        proofs = [dict(row, evidence=TAGS + row["release"] if row["release"].startswith("bc-radiance-") else None)
                  if row.get("evidence") else row for row in proofs]
    if power is None:
        power = read_proofs(REPO_ROOT / POWER)
    shipped = layouts(files)
    every = sorted({model for _, model, _, is_production in shipped if is_production})
    generated = "Generated by `python -m bigcherry feature-report --page`. Do not edit this file."
    if any(f.group not in GROUPS for f in CATALOG):
        raise ValueError("Every feature needs a known group")
    if kernels:
        lines = ["# BigCherry kernels", "", generated, "", f"[All features]({PAGE.name})", ""]
    else:
        lines = ["# BigCherry features", "", generated, "",
                 "Only `bc-serve` reads `x-bigcherry` settings. \"Not used\" means no shipped configuration turns the "
                 "feature on. A test shows the feature was active in the release or build named, which may have other "
                 "settings today; only the measured column says what it did.", ""]
        lines += [" · ".join(f"[{g}](#{g.lower().replace(' ', '-')})" for g in GROUPS), ""]
    current = None
    for feature in sorted(CATALOG, key=lambda f: GROUPS.index(f.group)):
        if kernels and feature.group != "Kernels":
            continue
        if not kernels and feature.group == "Kernels":
            lines += ["## Kernels", "",
                      f"[Kernel libraries, their rows and the kernel features]({KERNEL_PAGE.name})", ""]
            break
        if current != feature.group:
            current = feature.group
            lines += [f"## {current}", ""]
            if public and current == "Without P2P":
                lines += ["[How cards exchange data through host memory](without-p2p.md)", ""]
            if current == "Kernels":
                lines += libraries()
            if current == "Cache and sessions":
                lines += formats()
        if feature.maturity != "implemented":
            lines += [f"### {TEXT[feature.feature_id][0]} ({feature.maturity})", "", TEXT[feature.feature_id][1], ""]
            continue
        title, summary = TEXT[feature.feature_id]
        keys = feature.controls.split()
        lines += [f"### {title if title != current else title + ' overview'}", "", summary, ""]
        if feature.feature_id in DETAILS:
            lines += [DETAILS[feature.feature_id], ""]
        if feature.feature_id in LIMITS:
            lines += ["Limits: " + LIMITS[feature.feature_id], ""]
        if not keys:
            lines += ["On by itself; there is no key.", ""]
        else:
            who = "**bc-serve**" if all(k.startswith("x.") for k in keys) else (
                "bc-serve or plain radiance" if not any(k.startswith("x.") for k in keys)
                else "bc-serve for the `x-bigcherry` keys, either for the others")
            lines += ["Keys: " + ", ".join(f"`{k.replace('x.', 'x-bigcherry.', 1) if k.startswith('x.') else k}`"
                                           for k in keys) + f". Works with {who}.", ""]
        using: dict[str, dict] = {}
        production: dict[str, dict] = {}
        for _, model, config, is_production in shipped:
            found = settings(feature, config)
            for group in (using, production) if is_production else (using,):
                if found and len(found) > len(group.get(model, {})):
                    group[model] = found
        recorded = {p["model"] for p in proofs if p["feature_id"] == feature.feature_id}
        if feature.feature_id == "power_profile":
            lines += power_table(power, public)
        elif using or recorded:
            lines += ["| Model | Test | Measured |", "|---|---|---|"]
            for m in sorted(set(every) | set(using) | recorded):
                # a feature without a key cannot be switched off by a layout: an untested model is just untested
                test, measured = word(proofs, feature.feature_id, m, used=m in using or not keys)
                lines.append(f"| {m} | {test} | {measured} |")
            lines.append("")
        # an example comes from a production layout where one sets the feature
        best = production or using
        if best:
            model = max(sorted(best), key=lambda m: len(best[m]))
            lines += ["```yaml", example(model, best[model]), "```", ""]
            if any(shareable(value) != value for value in best[model].values()):
                lines += [HEAT_NOTE, ""]
    page = "\n".join(lines).rstrip() + "\n"
    if any(layout in page for layout, *_ in shipped):
        raise ValueError("Layout name in public feature page")
    if public:
        if re.search(r"\b(?:rad\d{4}|(?:GLM|NCK|ENG|RUM|RSC|KSR|VTP)\d{2,})\b|/(?:work|home|instances)/", page):
            raise ValueError("Private reference in public feature page")
    return page


def read_proofs(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
