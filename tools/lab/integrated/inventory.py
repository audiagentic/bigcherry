"""Bind the feature-report catalogue to stages and actual native serving receipts."""
import argparse
import json
from pathlib import Path

GATES = {
    31: "expert_workers expert_heat route_replay step_trace",
    32: "kernel_selection cache_format capacity launch_order",
    33: "expert_down_pair expert_split helper_prequeue helper_combine grouped_prefill",
    34: "collectives ownership tensor_parallel",
    35: "asymmetric_workers live_policy live_moves hot_replicas",
    36: ("prefix_cache kv_host_tier speculation mtp dflash2 adaptive_mtp suffix partial_proposals "
         "draft_fallback mixed_prefill power_profile vision_tower_placement mm_max_patches "
         "output_framing restart video_linear pipelined_prefill"),
    37: "sparse_streaming sparse_selection provider_parity external_parity",
}


def matrix(report, sessions):
    gates = {}
    for stage, names in GATES.items():
        for name in names.split():
            if name in gates:
                raise ValueError("duplicate migration gate: " + name)
            gates[name] = f"ENG{stage}"
    catalog = {row["feature_id"]: row for row in report["catalog"]}
    if len(catalog) != len(report["catalog"]) or catalog.keys() != gates.keys():
        raise ValueError(f"catalogue drift: {sorted(catalog.keys() ^ gates.keys())}")
    if report["gaps"] or report["inventory"]["unresolved_patch_references"]:
        raise ValueError("resolve provider gaps before comparison")
    result = {k: dict(v, gate=gates[k], observations={}, disposition="unverified")
              for k,v in catalog.items()}
    for session in sessions:
        effective = json.loads((session/"effective.v1.json").read_text())
        states = json.loads((session/"feature-states.v1.json").read_text())
        observed = {k: v["state"] for k,v in effective["features"].items()}
        for row in states:
            name = row["feature_id"]
            observed.setdefault(name, row["state"])
        for k, state in observed.items():
            if k not in result:
                raise ValueError("unmapped receipt: " + k)
            result[k]["observations"][session.name] = state
    return list(result.values())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("sessions", type=Path, nargs="+")
    args = p.parse_args()
    print(json.dumps(matrix(json.loads(args.report.read_text()), args.sessions), indent=2))
