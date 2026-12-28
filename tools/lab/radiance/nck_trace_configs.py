"""Generate isolated native KL jobs for NCK13 and NCK14. Does not use a GPU."""

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bigcherry import serving_layouts  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[3] / "layouts/radiance/test"


def model_config(root, devices, arm, chunk, minimum):
    single = arm == "r9700"
    name = arm if single else f"tp3-{arm}"
    config = yaml.safe_load((CONFIGS / f"nemochonk-{name}.yaml").read_text())
    model = config["models"]["nemochonk"]
    if len(devices) != 3 or len(set(devices)) != 3 or not all(devices):
        raise ValueError("expected three unique PCI addresses in XTX, XTX, R9700 order")
    if model["kv-cache-dtype"] != "bf16" or model["tp"] != (1 if single else 3):
        raise ValueError("unexpected reference geometry")
    for key in ("vision-tower-placement", "reasoning-effort-map"):
        model.pop(key, None)
    model.update(
        {
            "model": str(root / model["model"]),
            "rank-devices": devices[2] if single else ",".join(devices),
            "host-pool-mib": 49888 if single else 18336,
            "max-model-len": 8192,
            "max-num-batched-tokens": chunk,
            "max-num-seqs": 1,
            "num-speculative-tokens": 0,
            "pipelined-prefill": "off",
        }
    )
    if not single:
        if model["tp-wire"] != "exact" or model["p2p"] != "off":
            raise ValueError("unexpected wire")
        model["expert-split"] = "164,164,184"
        if minimum:
            model["pipelined-prefill"] = "on"
            model["pipelined-prefill-min-rows"] = minimum
    return {
        "server": {"kernels": serving_layouts.kernel_list(config)},
        "models": {"nemochonk": model},
    }


def generate(root, devices, corpus, out, chunk, minimum):
    out.mkdir()
    reference = out / "ref"

    def write(key, arm, ref, record=False, pipe=False):
        doc = model_config(root, devices, arm, chunk, minimum if pipe else 0)
        model = doc["models"]["nemochonk"]
        if record:
            model["kld-record"] = str(ref)
            model["kld-corpus"] = str(corpus)
        else:
            model["kld-ref"] = str(ref)
            model["kld-out"] = str(out / f"{key}.json")
        (out / f"{key}.yaml").write_text(yaml.safe_dump(doc))

    write("record", "r9700", reference, record=True)
    write("reference", "r9700", reference)
    (out / "reference").mkdir()
    for arm in ("pair", "three"):
        for key in (arm, "forced" + arm):
            write(key, arm, reference)
            (out / key).mkdir()
        prefix = f"{arm}{chunk}-"
        serial = out / (prefix + "ref")
        write(prefix + "record", arm, serial, record=True)
        write(prefix + "self", arm, serial)
        for key in ("pipe", "timeline", "tp1"):
            write(prefix + key, arm, reference if key == "tp1" else serial, pipe=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", required=True, type=Path)
    parser.add_argument(
        "--ranks", required=True, help="three comma-separated PCI addresses"
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--chunk", type=int, choices=(2048, 4096), default=2048)
    parser.add_argument(
        "--minimum", type=int, choices=(256, 512, 1024, 2048), default=256
    )
    args = parser.parse_args()
    generate(
        args.model_root.resolve(),
        args.ranks.split(","),
        args.corpus.resolve(),
        args.out.resolve(),
        args.chunk,
        args.minimum,
    )
