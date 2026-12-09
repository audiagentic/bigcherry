#!/usr/bin/env python3
"""Card-free per-layer expert table for the expert layout planner (RHP26 step 1).

For an MoE model this prints, with no card and no literal sizes:

  * per layer and per container format ("tier"): the routed-expert bytes, from the container's own tensor directory;
  * per layer: the routing heat mass, from a raw heat snapshot (uint32[128][experts], the native histogram);
  * the VRAM budget the engine's planner resolved (experts plane, KV plane, KV bytes per token) from a native manifest;
  * for each tier, how many layers the expert budget could hold fully local, and what today's heat-only placement
    (hottest experts first across all layers) leaves remote: remote heat mass and layers that still hold any remote
    expert (those keep their mailbox graph nodes).
  * the context each KV budget holds.

Inputs are `rad-info -v` listings (run here from a release's rad-info), a heat snapshot and a native manifest JSON.

  layer_tier_table.py --rad-info BIN --tier NAME=PATH [--tier NAME=PATH ...] --heat H --manifest M.json [--json]
                      [--tier-manifest NAME=M.json ...] [--idle-us US]

Step 2 prices the frontier: each fully local layer stops costing its mailbox graph nodes (`--idle-us` per layer per pass, the
RHP25 idle-layer measurement) against the remote heat it gives up, and each tier is judged against its own planner answer
(`--tier-manifest`; a tier without one uses `--manifest`). The context equivalent of a layer is the KV tokens its expert bytes
would hold if the planner could trade expert bytes for KV bytes one for one (an upper bound: the planes are sized together).
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import subprocess
import sys
from pathlib import Path

HEAT_LAYERS = 128  # the native histogram snapshot is padded to 128 layers
UNITS = {"B": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30}
EXPERT = re.compile(r"^\s*blk\.(\d+)\.ffn_(gate_up|down)_exps\.(\d+)\.weight\s+\S+\s+\S+\s+([\d.]+) (B|KiB|MiB|GiB)\s+@(\d+)")


class TableError(RuntimeError):
    pass


def parse_experts(text: str) -> dict[int, dict[int, int]]:
    """layer -> expert -> bytes of its gate_up and down tensors together.

    The directory prints sizes to two decimals, so the exact stride is taken from the offsets where the next tensor of
    the same layer follows (gate_up to down is exact; the stride includes alignment padding, which is what the planes
    occupy); the printed size is used only for the last tensor of a layer.
    """
    rows: dict[int, dict[tuple[int, str], tuple[int, int]]] = {}
    for line in text.splitlines():
        m = EXPERT.match(line)
        if not m:
            continue
        layer, kind, expert = int(m[1]), m[2], int(m[3])
        printed = round(float(m[4]) * UNITS[m[5]])
        rows.setdefault(layer, {})[(expert, kind)] = (int(m[6]), printed)
    if not rows:
        raise TableError("no routed expert tensors in the listing")
    out: dict[int, dict[int, int]] = {}
    for layer, tensors in rows.items():
        experts = sorted({e for e, _ in tensors})
        per: dict[int, int] = {}
        for i, e in enumerate(experts):
            try:
                gu, down = tensors[(e, "gate_up")], tensors[(e, "down")]
            except KeyError as exc:
                raise TableError(f"layer {layer} expert {e} lacks a {exc.args[0][1]} tensor") from exc
            nxt = tensors.get((experts[i + 1], "gate_up")) if i + 1 < len(experts) else None
            per[e] = (nxt[0] - gu[0]) if nxt and nxt[0] > gu[0] else gu[1] + down[1]
        out[layer] = per
    return out


def load_heat(path: Path, experts: int) -> list[list[int]]:
    raw = path.read_bytes()
    want = HEAT_LAYERS * experts * 4
    if len(raw) != want:
        raise TableError(f"{path}: {len(raw)} bytes, want {want} (uint32[{HEAT_LAYERS}][{experts}])")
    flat = struct.unpack(f"<{HEAT_LAYERS * experts}I", raw)
    return [list(flat[layer * experts:(layer + 1) * experts]) for layer in range(HEAT_LAYERS)]


def budget_from_manifest(path: Path) -> dict:
    m = json.loads(path.read_text(encoding="utf-8"))
    try:
        mem = m["spec"]["plan"]["engine_memory"]["expected"]
        inputs = m["spec"]["plan"]["resource_inputs"]
        return {
            "experts_plane_bytes": mem["vram"]["experts"],
            "kv_plane_bytes": mem["vram"]["kv_resolved"],
            "kv_bytes_per_token": inputs["kv_bytes_per_token"],
            "kv_one_session_bytes": mem["kv_one_session"]["bytes"],
            "cards": len(mem["vram"]["cards"]),
            "kv_dtype": m["spec"]["processes"]["engine"]["execution"]["kv_cache_dtype"],
        }
    except KeyError as exc:
        raise TableError(f"{path}: manifest lacks {exc}") from exc


def heat_only_placement(layer_bytes: dict[int, dict[int, int]], heat: list[list[int]], budget: int) -> dict:
    """Today's policy: hottest experts first across all layers until the budget is full (no layer awareness)."""
    items = []
    for layer, per in layer_bytes.items():
        for e, b in per.items():
            items.append((heat[layer][e], layer, e, b))
    items.sort(key=lambda t: (-t[0], t[1], t[2]))
    used, local = 0, set()
    for h, layer, e, b in items:
        if used + b > budget:
            continue
        used += b
        local.add((layer, e))
    total = sum(t[0] for t in items)
    remote_mass = sum(t[0] for t in items if (t[1], t[2]) not in local)
    layers_remote = sorted({t[1] for t in items if (t[1], t[2]) not in local})
    return {"local_experts": len(local), "local_bytes": used, "remote_heat_fraction": remote_mass / total if total else 0.0,
            "layers_with_remote": len(layers_remote), "layers": len(layer_bytes)}


def pruned_frontier(layer_bytes: dict[int, dict[int, int]], heat: list[list[int]], budget: int,
                    idle_us: float = 0.0, kv_bytes_per_token: int = 0) -> list[dict]:
    """For p = 0.. fully local layers (highest heat mass first), the rest of the budget placed heat-only over the other
    layers: remote heat fraction and layers that still hold remote work. Layers that are local whole cost no mailbox
    nodes; this is the trade the layer-aware planner has to price."""
    order = sorted(layer_bytes, key=lambda l: (-sum(heat[l]), l))
    total = sum(sum(heat[l]) for l in layer_bytes)
    rows, used = [], 0
    for p, layer in enumerate([None] + order):
        if layer is not None:
            used += sum(layer_bytes[layer].values())
            if used > budget:
                break
        pruned = set(order[:p])
        rest = {l: per for l, per in layer_bytes.items() if l not in pruned}
        h = heat_only_placement(rest, heat, budget - used) if rest else {"remote_heat_fraction": 0.0, "layers_with_remote": 0}
        rest_mass = sum(sum(heat[l]) for l in rest)
        rows.append({"pruned_layers": p, "remote_heat_fraction": h["remote_heat_fraction"] * rest_mass / total if total else 0.0,
                     "layers_with_remote": h["layers_with_remote"], "pruned_bytes": used})
    base = rows[0] if rows else None
    for i, r in enumerate(rows):
        prev = rows[i - 1] if i else None
        r["layers_saved"] = base["layers_with_remote"] - r["layers_with_remote"]
        r["saved_us_per_pass"] = r["layers_saved"] * idle_us
        r["extra_remote_heat"] = r["remote_heat_fraction"] - base["remote_heat_fraction"]
        r["context_equiv_tokens"] = r["pruned_bytes"] // kv_bytes_per_token if kv_bytes_per_token else 0
        # what this one more fully local layer buys and costs
        r["step_us_saved"] = r["saved_us_per_pass"] - prev["saved_us_per_pass"] if prev else 0.0
        r["step_tokens_equiv"] = r["context_equiv_tokens"] - prev["context_equiv_tokens"] if prev else 0
        r["step_extra_remote_heat"] = r["remote_heat_fraction"] - prev["remote_heat_fraction"] if prev else 0.0
    return rows


def tier_report(layer_bytes: dict[int, dict[int, int]], heat: list[list[int]], budget: int,
                idle_us: float = 0.0, kv_bytes_per_token: int = 0) -> dict:
    totals = {layer: sum(per.values()) for layer, per in layer_bytes.items()}
    used, full = 0, 0
    for b in sorted(totals.values()):
        if used + b > budget:
            break
        used += b
        full += 1
    return {"layer_bytes": totals, "total_bytes": sum(totals.values()), "layers_fully_local_at_budget": full,
            "heat_only": heat_only_placement(layer_bytes, heat, budget),
            "frontier": pruned_frontier(layer_bytes, heat, budget, idle_us, kv_bytes_per_token)}


def run_rad_info(binary: str, rad: str) -> str:
    env = {"HIP_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": "-1", "PATH": "/usr/bin:/bin"}
    p = subprocess.run([binary, "-v", rad], capture_output=True, text=True, env=env)
    if p.returncode != 0:
        raise TableError(f"{binary} -v {rad}: exit {p.returncode}: {p.stderr[-300:]}")
    return p.stdout


def build(tiers: dict[str, str], heat_path: Path, manifest: Path, rad_info: str | None, listings: dict[str, str] | None = None,
          tier_manifests: dict[str, Path] | None = None, idle_us: float = 45.0) -> dict:
    budget = budget_from_manifest(manifest)
    tier_manifests = tier_manifests or {}
    for name in tier_manifests:
        if name not in tiers:
            raise TableError(f"--tier-manifest {name}: no such tier")
    budgets = {n: budget_from_manifest(tier_manifests[n]) if n in tier_manifests else budget for n in tiers}
    parsed = {}
    for name, rad in tiers.items():
        text = listings[name] if listings else run_rad_info(rad_info, rad)
        parsed[name] = parse_experts(text)
    first = next(iter(parsed.values()))
    n_experts = len(first[min(first)])
    for name, p in parsed.items():
        if sorted(p) != sorted(first) or any(len(v) != n_experts for v in p.values()):
            raise TableError(f"tier {name}: layers or expert counts differ from the first tier")
    heat = load_heat(heat_path, n_experts)
    layers = sorted(first)
    mass = {layer: sum(heat[layer]) for layer in layers}
    report = {"budget": budget, "experts_per_layer": n_experts, "layers": len(layers),
              "heat_mass_by_layer": mass,
              "max_context_tokens": budget["kv_plane_bytes"] // budget["kv_bytes_per_token"],
              "idle_us_per_layer_pass": idle_us,
              "tiers": {n: tier_report(p, heat, budgets[n]["experts_plane_bytes"], idle_us, budgets[n]["kv_bytes_per_token"])
                        for n, p in parsed.items()}}
    for n in parsed:
        report["tiers"][n]["budget"] = budgets[n]
        report["tiers"][n]["max_context_tokens"] = budgets[n]["kv_plane_bytes"] // budgets[n]["kv_bytes_per_token"]
    return report


def render(report: dict) -> str:
    b = report["budget"]
    out = [f"budget: experts plane {b['experts_plane_bytes'] / 2**30:.2f} GiB, KV plane {b['kv_plane_bytes'] / 2**30:.2f} GiB "
           f"({b['kv_dtype']}, {b['kv_bytes_per_token']} B/token, {report['max_context_tokens']} tokens), {b['cards']} cards",
           f"{report['layers']} layers x {report['experts_per_layer']} experts"]
    for name, t in report["tiers"].items():
        h = t["heat_only"]
        out.append(f"tier {name}: experts {t['total_bytes'] / 2**30:.2f} GiB; layers fully local at the budget "
                   f"{t['layers_fully_local_at_budget']}/{report['layers']}; heat-only placement keeps "
                   f"{h['local_experts']} experts local ({h['local_bytes'] / 2**30:.2f} GiB), remote heat "
                   f"{h['remote_heat_fraction'] * 100:.2f}%, layers with remote work {h['layers_with_remote']}/{h['layers']}")
    for name, t in report["tiers"].items():
        tb = t["budget"]
        out.append(f"frontier {name}: budget experts {tb['experts_plane_bytes'] / 2**30:.2f} GiB, KV {tb['kv_plane_bytes'] / 2**30:.2f} GiB "
                   f"({tb['kv_bytes_per_token']} B/token, {t['max_context_tokens']} tokens), idle {report['idle_us_per_layer_pass']:g} us/layer/pass")
        out.append("  local layers  remote heat  extra   layers w/ remote  saved us/pass  tokens-equiv of local bytes")
        step = max(1, len(t["frontier"]) // 8)
        for r in t["frontier"][::step] + ([t["frontier"][-1]] if (len(t["frontier"]) - 1) % step else []):
            out.append(f"  {r['pruned_layers']:>11}  {r['remote_heat_fraction'] * 100:9.2f}%  {r['extra_remote_heat'] * 100:+5.2f}%  "
                       f"{r['layers_with_remote']:>16}  {r['saved_us_per_pass']:>13.0f}  {r['context_equiv_tokens']:>12}")
    out.append("layer " + " ".join(f"{n:>12}" for n in report["tiers"]) + "   heat share")
    total = sum(report["heat_mass_by_layer"].values()) or 1
    for layer in sorted(report["heat_mass_by_layer"]):
        cols = " ".join(f"{t['layer_bytes'][layer] / 2**20:>9.1f}MiB" for t in report["tiers"].values())
        out.append(f"{layer:>5} {cols}   {report['heat_mass_by_layer'][layer] / total * 100:6.2f}%")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rad-info", required=True, help="a release's rad-info binary")
    ap.add_argument("--tier", action="append", required=True, metavar="NAME=PATH")
    ap.add_argument("--heat", required=True, type=Path, help="raw uint32[128][experts] heat snapshot")
    ap.add_argument("--manifest", required=True, type=Path, help="a native manifest JSON carrying the planner's resolved budget")
    ap.add_argument("--tier-manifest", action="append", default=[], metavar="NAME=M.json",
                    help="the planner answer of one tier, when it differs from --manifest")
    ap.add_argument("--idle-us", type=float, default=45.0, help="idle-layer cost per layer per pass (RHP25 measured 45)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        tiers = dict(t.split("=", 1) for t in args.tier)
        tm = {k: Path(v) for k, v in (t.split("=", 1) for t in args.tier_manifest)}
        report = build(tiers, args.heat, args.manifest, args.rad_info, tier_manifests=tm, idle_us=args.idle_us)
    except (TableError, ValueError) as exc:
        print(f"layer_tier_table: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=1) if args.json else render(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
