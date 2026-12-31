"""Replace only the DFly2.1 planes in a private copy of the pinned HY01 RAM model."""

import argparse
import hashlib
import json
import os
import shutil
import struct
from contextlib import ExitStack
from pathlib import Path

import numpy as np

HEADER = 12582912
FILE_SIZE = 215433449472
DIRECTORY_SHA = "a038c784edef35b85c38dd998b048c8012508e7b6d003632b39156d7aa1f7d0e"
TENCENT = "321732aa892fa55f9f430e19162be9e6032a452d0952bd061736dc4efa97e48f"
DBLAZE = "bfaec8fba702858be0ab79366f4b5f64c1540b4c952572b0b762bb8c9138af8b"


def require(ok, part):
    if not ok:
        raise ValueError(f"incompatible Hy4.1 draft input: {part}")


def directory(model):
    require(os.fstat(model.fileno()).st_size == FILE_SIZE, "file length")
    model.seek(0)
    head = model.read(HEADER)
    require(hashlib.sha256(head).hexdigest() == DIRECTORY_SHA, "RAM model directory")
    strings, _, _, _, table, count, planes, _ = struct.unpack_from("<8Q", head, 56)
    result = {}
    for i in range(count):
        offset = table + 136 * i
        at = strings + struct.unpack_from("<Q", head, offset)[0]
        name = head[at:head.index(b"\0", at)].decode()
        if name.startswith("dfly."):
            n, first = struct.unpack_from("<IQ", head, offset + 92)
            result[name[5:]] = [struct.unpack_from("<QQ", head, planes + 16 * j)
                                for j in range(first, first + n)]
    require(len(result) == 87, "DFly directory")
    return result


def tensors(path, sha):
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == sha, path.name)
        f.seek(0)
        size, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(size))
        data = {}
        for name, desc in header.items():
            if name == "__metadata__":
                continue
            require(name.startswith("model.dfly_layers."), name)
            lo, hi = desc["data_offsets"]
            f.seek(8 + size + lo)
            data[name.removeprefix("model.dfly_layers.")] = f.read(hi - lo)
        require(len(data) == 131, "tensor count")
        return data


def widen(data):
    # Tencent packs eight unsigned nibbles per little-endian word with zero at 8.
    packed = np.frombuffer(data, dtype=np.uint8)
    result = np.empty(len(packed) * 2, dtype=np.int8)
    result[0::2] = packed & 15
    result[1::2] = packed >> 4
    result -= 8
    return result.tobytes()


def convert(weights):
    pending = dict(weights)
    result = {}

    def copy(target, source):
        result[target] = [pending.pop(source)]

    def fp8(target, *sources):
        result[target] = [b"".join(pending.pop(s + suffix) for s in sources)
                          for suffix in (".weight", ".weight_scale")]

    for i in range(5):
        src, dst = f"{i}.", f"blk.{i}."
        for target, source in (
            ("attn_norm", "input_layernorm"), ("ffn_norm", "post_attention_layernorm"),
            ("attn_kv_a", "self_attn.kv_a_proj_with_mqa"), ("attn_kv_b", "self_attn.kv_b_proj"),
            ("attn_kv_a_norm", "self_attn.kv_a_layernorm"), ("attn_q_a", "self_attn.q_a_proj"),
            ("attn_q_a_norm", "self_attn.q_a_layernorm"), ("attn_post_norm", "self_attn.post_proj_norm"),
        ):
            copy(dst + target + ".weight", src + source + ".weight")
        copy(dst + "attn_sinks.weight", src + "self_attn.learnable_sink_param")
        for target, source in (("attn_gate", "self_attn.linear_gate"), ("attn_q_b", "self_attn.q_b_proj"),
                               ("attn_output", "self_attn.o_proj"), ("ffn_down", "mlp.down_proj")):
            fp8(dst + target + ".weight", src + source)
        fp8(dst + "ffn_gate_up.weight", src + "mlp.gate_proj", src + "mlp.up_proj")
    for target, source in (
        ("confidence.bias", "confidence_head.proj.bias"), ("confidence.weight", "confidence_head.proj.weight"),
        ("fusion.weight", "mtp_fusion.eh_proj.weight"), ("fusion_embed_norm.weight", "mtp_fusion.enorm.weight"),
        ("fusion_hidden_norm.weight", "mtp_fusion.hnorm.weight"), ("output_norm.weight", "final_norm.weight"),
    ):
        copy(target, source)
    for name in ("gate", "gate1", "gate2"):
        copy("fusion_" + name, "mtp_fusion." + name)
    for name in ("slot_scale", "embed_norm.weight", "hidden_norm.weight"):
        copy("logit_correct_" + name, "logit_correction." + name)
    for name in ("down", "gate", "up", "out"):
        source = "logit_correction." + name + "_proj.weight"
        rows, cols = struct.unpack("<qq", pending.pop(source + "_shape"))
        codes = widen(pending.pop(source + "_packed"))
        require(len(codes) == rows * cols, source)
        result["logit_correct_" + name + ".weight"] = [codes, pending.pop(source + "_scale")]
    fp8("output.weight", "lm_head")
    require(not pending, "unmapped draft weights")
    return result


def check(model, entries, data):
    require(entries.keys() == data.keys(), "logical names")
    matched = 0
    for name, planes in entries.items():
        for i, ((offset, size), blob) in enumerate(zip(planes, data[name], strict=True)):
            require(len(blob) == size, f"{name} plane {i} length")
            model.seek(offset)
            require(model.read(size) == blob, f"{name} plane {i} data")
            matched += 1
    print(f"verified {len(entries)} weights, {matched} planes", flush=True)


def replace(source, reference, candidate, output):
    with source.open("rb") as src:
        entries = directory(src)
        base = convert(tensors(reference, TENCENT))
        check(src, entries, base)
        new = convert(tensors(candidate, DBLAZE))
        require(base.keys() == new.keys(), "replacement names")
        changes = []
        for name, planes in entries.items():
            for (offset, size), old, blob in zip(planes, base[name], new[name], strict=True):
                require(len(blob) == size, name)
                if blob != old:
                    changes.append((offset, blob))
        print(f"changed {len(changes)} planes", flush=True)
        require(changes, "empty replacement")
        if output is None:
            return
        publish(src, output, changes, new)


def publish(src, output, changes, new):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    require(shutil.disk_usage(output.parent).free > FILE_SIZE, "free space")
    # Only remove a temporary file we successfully created. Link atomically
    # so even a destination created during the copy is never overwritten.
    temp = output.with_name(output.name + ".partial")
    with ExitStack() as cleanup:
        with open(temp, "x+b", opener=lambda path, flags: os.open(path, flags, 0o600)) as dest:
            cleanup.callback(temp.unlink, missing_ok=True)
            src.seek(0)
            shutil.copyfileobj(src, dest, 16 << 20)
            for offset, blob in changes:
                dest.seek(offset)
                dest.write(blob)
            dest.flush()
            os.fsync(dest.fileno())
            check(dest, directory(dest), new)
        os.link(temp, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, help="New private RAM model. Omit to check the conversion only.")
    args = parser.parse_args()
    replace(args.source, args.reference, args.candidate, args.output)
