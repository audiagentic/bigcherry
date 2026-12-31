"""Materialise one native HY01 layout from the shared settings and a build role."""
import argparse
from pathlib import Path

import yaml

BASE = Path(__file__).with_name("hy41-shared.yaml")
TRIALS = ("tuned", "overlap", "locked", "draft2", "draft4")
ROLES = ("shared", "engine", "prefill", "cold", "owner", "draft", "switch", "tp3", "helpers", "1m-512")


def attach_helpers(settings, rows, *, tail=False, trained=True, lanes=1):
    groups = yaml.safe_load(BASE.with_name("helper-roles.yaml").read_text())
    settings["helpers"] = groups["group" if tail else "single"]
    seed = "trained" if trained else "cold"
    settings["handoff"] = {
        "max-rows": rows, "heat": f"@layouts/heat/{seed}.bin", "heat-form": "hot-first",
        "histogram-period-s": 1, "small-lanes": [lanes, 32],
    }
    settings["helper"] = {"combine": True}


def layout(role, trial=None):
    if trial is not None and (role != "prefill" or trial not in TRIALS):
        raise ValueError("use a named trial on the four-device prefill layout")
    if role not in ROLES:
        raise ValueError(f"unknown HY01 build role {role}")
    cfg = yaml.safe_load(BASE.read_text())
    model, server, bc = cfg["models"]["hy41"], cfg["server"], cfg["x-bigcherry"]
    memory = bc["memory"]
    if role in ("owner", "tp3", "helpers", "1m-512"):
        del memory["host-pool-mib"]
    if role in ("helpers", "1m-512"):
        # Keep the first tensor group and use the configured external workers.
        cfg["cards"] = [0]
        model["tp"] = 1
        for key in ("per-card-budget", "tp-wire", "tp-ownership", "p2p"):
            del model[key]
        server["kernels"] = "libr4d-bc,libr4d,libr3moe,libgeneric,spechub,libref"
        bc["ranks"] = bc["ranks"][:1]
        if role == "helpers":
            bc["description"] = "Hy4.1 one engine and three expert helpers"
            model["max-num-batched-tokens"] = 1024
        else:
            bc["description"] = "Hy4.1 at 1M with three helpers, two draft tokens and a trained heat file"
            model["num-speculative-tokens"] = 2
        attach_helpers(bc, model["max-num-batched-tokens"], tail=True,
                       trained=role == "1m-512", lanes=1 + model["num-speculative-tokens"])
    elif role == "tp3":
        # The earlier TP3 control has the opposite rank order.
        bc["ranks"].reverse()
        bc["description"] = "Hy4.1-Flash INT4 on two XTX and one R9700 with RAM-backed Engram tables and no drafting"
        del model["per-card-budget"]
        model["tp-ownership"] = "kv=8,8,16;q=8,8,16;ffn=4608,4608,4608"
        model["max-num-batched-tokens"] = 256
        server["kernels"] = ",".join(k for k in server["kernels"].split(",")
                                     if k not in ("libr3moe_gfx11", "libr3moe"))
    elif role in ("owner", "cold"):
        if role == "owner":
            bc["description"] = "HY01 short-context prototype, attention forced to rank 0 in plugin"
            model["kv-cache-tokens"] = model["max-model-len"] = 32768
        attach_helpers(bc, model["max-num-batched-tokens"])
    elif role in ("engine", "prefill"):
        server["kernels"] = "libhyfour," + server["kernels"]
        server["port"] = 18417
        model["max-num-seqs"] = 8
        memory["host-pool-mib"] = 17927
        if role == "prefill":
            model["max-num-batched-tokens"] = 1024
    elif role in ("draft", "switch"):
        memory["host-pool-mib"] = 16384
        if role == "draft":
            model["num-speculative-tokens"] = 2
        else:
            server["kernels"] = "libhyroute_gfx1100,libhyroute_gfx1201," + server["kernels"]
    if trial:
        bc["tuning"] = {"tune-pin": "all_reduce:nblocks=4,nthreads=256,ts_pieces=4,ts_fuse=1,ts_once=1,ts_duplex=1"}
        if trial in ("overlap", "locked"):
            memory["host-kv-mib"] = 4096
            model["kv-cache-method"] = "overlap"
            if trial == "locked":
                bc["description"] = "Hy4.1 with one shared 1M INT8 pool and an integrated expert device"
        elif trial.startswith("draft"):
            model.update({"num-speculative-tokens": int(trial[-1]), "draft-max-lanes": 1, "draft-hybrid": "off"})
    return cfg


class LayoutDumper(yaml.SafeDumper):
    """Keep only short lists and small leaf records inline."""

    def represent_mapping(self, tag, mapping, flow_style=None):
        return super().represent_mapping(tag, mapping, False if len(mapping) > 4 or "kernels" in mapping else None)


def render(role, folder, trial=None):
    name = role if role in ("owner", "tp3", "helpers", "1m-512") else "shared"
    path = folder / f"hy41-{name}.yaml"
    path.write_text(yaml.dump(layout(role, trial), Dumper=LayoutDumper, sort_keys=False, default_flow_style=None, width=240))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=(*ROLES, "controls"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--trial", choices=TRIALS, help="Apply measured overrides to the prefill layout")
    args = parser.parse_args()
    if args.trial and args.role != "prefill":
        parser.error("--trial requires prefill")
    for role in (("tp3", "helpers", "1m-512") if args.role == "controls" else (args.role,)):
        render(role, args.folder, args.trial)
