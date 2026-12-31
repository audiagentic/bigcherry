"""Materialise the dedicated ENG39 profile for the native serving front."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from draft_weights import DIRECTORY_SHA, FILE_SIZE, HEADER, directory
from layout import render

HERE = Path(__file__).resolve().parent


STOCK_PLANES = "075a9932eeb1619ab66a0e6e8351f4f9c7d305b6be99e9cac795aa3d1c8d704e"


def verify_inputs(model, heat, expected_heat):
    if heat.stat().st_size != 262144 or hashlib.sha256(heat.read_bytes()).hexdigest() != expected_heat:
        raise ValueError("wrong expert heat map")
    # The DBlaze trial has the same model directory but different plane
    # bytes. Refuse it even though the locked target disables drafting.
    with model.open("rb") as stream:
        sha = hashlib.sha256()
        for sections in directory(stream).values():
            for offset, size in sections:
                stream.seek(offset)
                sha.update(stream.read(size))
        if sha.hexdigest() != STOCK_PLANES:
            raise ValueError("wrong stock DFly planes")


def emit(path, layout, header, inputs=None):
    data = json.loads(path.read_text())
    tensor = data["engine_archs"]
    expert = data["expert_device"]
    cold = data["cold_experts_per_layer"]
    if tensor != ["gfx1201", "gfx1100", "gfx1100"] or expert["arch"] != "gfx1030":
        raise ValueError("the locked kernel build does not implement that role map")
    if cold != [34, 39, 39] or expert["min_free_mib"] != 16300:
        raise ValueError("unqualified cold bank or expert memory floor")
    if not re.fullmatch("[0-9a-f]{64}", data["heat_sha256"]):
        raise ValueError("invalid heat digest")
    if inputs:
        verify_inputs(*inputs, data["heat_sha256"])
    layout.mkdir(exist_ok=True)
    render("prefill", layout, "locked")
    if hashlib.sha256((layout / "hy41-shared.yaml").read_bytes()).hexdigest() != data["layout_sha256"]:
        raise ValueError("the generated layout changed, qualify the new layout before changing the lock")
    data.update(directory_sha256=DIRECTORY_SHA, file_size=FILE_SIZE, header_size=HEADER)
    body = json.dumps(data, sort_keys=True, separators=(",", ":"))
    header.write_text("#pragma once\nnamespace bc::serving::hy41 {\n"
                      "inline constexpr char profile[] = " + json.dumps(body) + ";\n}\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("layout", type=Path)
    cli.add_argument("header", type=Path)
    cli.add_argument("--inputs", type=Path, nargs=2, metavar=("MODEL", "HEAT"))
    args = cli.parse_args()
    emit(HERE / "target.json", args.layout, args.header, args.inputs)
