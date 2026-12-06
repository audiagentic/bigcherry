#!/usr/bin/env python3
"""A four-layer container at a chosen FFN width, converted by the production converter, for rad-kbench at shapes a served
rank runs but no whole container has.

rad-kbench declares at world 1 and takes every geometry from the container, so the per-rank widths of an uneven
tensor-parallel split (17408 = 6656 + 6656 + 4096) are reachable only through a container of that width. This slices the
first four layers (one full-attention interval) of a checkpoint (gate/up rows and down columns cut to --width; embedding, head and norms whole), writes it as
one safetensors file beside the source's config and tokenizer files, and runs rad-convert with the given recipe, in which
calibrated GPTQ rules become round-to-nearest (stored layouts are the same; the bits differ, the timings do not) and rules
for tensors the slice does not hold are dropped.

  shape_container.py --source HF_DIR --width 6656 --recipe RECIPE --convert RAD_CONVERT --home HOME --kernels LIBS --out DIR --container FILE [--set K=V ...]

Then:  rad-kbench -m <the converted container in DIR> --home HOME --kernels libr3:libref --op gemm_nt_q --max-tok 2048 --bench --report R.md
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

LAYERS = 4   # one full-attention interval: the architecture binds its KV group to a full-attention layer
KEEP = re.compile(r"^(lm_head\.weight|model\.language_model\.(embed_tokens\.weight|norm\.weight|layers\.[0-%d]\..*))$" % (LAYERS - 1))
SIDE_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json",
              "chat_template.jinja", "special_tokens_map.json")


def read_index(source: Path) -> dict[str, str]:
    index = source / "model.safetensors.index.json"
    return json.loads(index.read_text())["weight_map"]


def read_tensor(path: Path, name: str):
    """(dtype, shape, bytes) of one tensor of a safetensors file."""
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        meta = header[name]
        a, b = meta["data_offsets"]
        f.seek(8 + n + a)
        return meta["dtype"], meta["shape"], f.read(b - a)


def slice_ffn(name: str, dtype: str, shape: list[int], data: bytes, width: int):
    """gate/up keep the first `width` rows, down the first `width` columns (2-byte elements)."""
    import numpy as np
    if dtype not in ("BF16", "F16"):
        raise SystemExit(f"{name}: {dtype} not handled")
    a = np.frombuffer(data, dtype=np.uint16).reshape(shape)
    if re.search(r"\.mlp\.(gate|up)_proj\.weight$", name):
        a = a[:width]
    elif re.search(r"\.mlp\.down_proj\.weight$", name):
        a = a[:, :width]
    else:
        return shape, data
    a = np.ascontiguousarray(a)
    return list(a.shape), a.tobytes()


def write_checkpoint(source: Path, out: Path, width: int) -> None:
    names = sorted(n for n in read_index(source) if KEEP.match(n))
    if not any(".mlp.gate_proj" in n for n in names):
        raise SystemExit("the source holds no layer-0 MLP; wrong checkpoint?")
    weight_map = read_index(source)
    tensors, offset = {}, 0
    blobs = []
    for name in names:
        dtype, shape, data = read_tensor(source / weight_map[name], name)
        shape, data = slice_ffn(name, dtype, shape, data, width)
        tensors[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
        blobs.append(data)
    header = json.dumps(tensors).encode()
    header += b" " * (-len(header) % 8)
    with (out / "model.safetensors").open("wb") as f:
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        for blob in blobs:
            f.write(blob)
    config = json.loads((source / "config.json").read_text())
    text = config.get("text_config", config)
    text["num_hidden_layers"] = LAYERS
    text["intermediate_size"] = width
    text["mtp_num_hidden_layers"] = 0
    if "layer_types" in text:
        text["layer_types"] = text["layer_types"][:LAYERS]
    config.pop("vision_config", None)
    (out / "config.json").write_text(json.dumps(config, indent=1))
    for side in SIDE_FILES:
        if (source / side).is_file():
            shutil.copy(source / side, out / side)


def rtn_recipe(recipe: Path, out: Path) -> None:
    """The recipe with calibrated GPTQ rules as RTN and the rules of tensors the slice lacks (drafter) dropped."""
    lines = []
    for line in recipe.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line.startswith("dflash.") or line.startswith("mtp."):
            continue
        line = re.sub(r"^(\S+\s+)gptq\b", r"\1rtn", line)
        line = re.sub(r"\s+calib=\S+", "", line)
        lines.append(line)
    out.write_text("\n".join(lines) + "\n")


def main(argv) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--width", required=True, type=int)
    p.add_argument("--recipe", required=True, type=Path)
    p.add_argument("--convert", required=True, type=Path, help="rad-convert of the Radiance version under test")
    p.add_argument("--home", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path, help="new directory for the sliced checkpoint and the recipe")
    p.add_argument("--container", required=True, type=Path, help="the container file to write")
    p.add_argument("--kernels", help="rad-convert --kernels (the libraries the recipe is checked against)")
    p.add_argument("--kv-cache-dtype", help="rad-convert --kv-cache-dtype (the cache width declare is run at)")
    p.add_argument("--set", action="append", default=[], metavar="K=V", help="passed to rad-convert --set")
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    checkpoint = args.out / "checkpoint"
    checkpoint.mkdir()
    write_checkpoint(args.source, checkpoint, args.width)
    recipe = args.out / "recipe"
    rtn_recipe(args.recipe, recipe)
    command = [str(args.convert), str(checkpoint), "--home", str(args.home), "--recipe", str(recipe), "-o", str(args.container)]
    if args.kernels:
        command += ["--kernels", args.kernels]
    if args.kv_cache_dtype:
        command += ["--kv-cache-dtype", args.kv_cache_dtype]
    for kv in args.set:
        command += ["--set", kv]
    print(" ".join(command), flush=True)
    return subprocess.run(command).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
