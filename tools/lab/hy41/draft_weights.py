"""Replace only the DFly2.1 planes in a private copy of the Hy4.1 RAM model."""

import argparse
import math
import json
import os
import shutil
import struct
from contextlib import ExitStack
from pathlib import Path

import numpy as np

def require(ok, part):
    if not ok:
        raise ValueError(f"incompatible Hy4.1 draft input: {part}")


def directory(model):
    model.seek(0)
    raw = model.read(184)
    require(len(raw) == 184, "file length")
    magic, version, length, arch = struct.unpack_from("<4sIQQ", raw)
    require((magic, version) == (b"RAD1", 2) and length == os.fstat(model.fileno()).st_size, "RAD header")
    start, span = struct.unpack_from("<QQ", raw, 168)
    require(184 <= start <= min(length, 256 << 20) and span <= length - start, "data bounds")
    model.seek(0)
    head = model.read(start)
    strings, size, _, _, table, count, planes, total = struct.unpack_from("<8Q", head, 56)
    require(len(head) == start and strings + size <= start and table + 136 * count <= start
            and planes + 16 * total <= start, "directory bounds")

    def string(index):
        require(index < size, "name offset")
        return head[strings + index:head.index(b"\0", strings + index, strings + size)].decode()

    require(string(arch) == "hyv4flash", "architecture")
    result, ranges = {}, []
    for i in range(count):
        offset = table + 136 * i
        name = string(struct.unpack_from("<Q", head, offset)[0])
        n, first, at, length = struct.unpack_from("<IQQQ", head, offset + 92)
        require(start <= at and at + length <= start + span and first + n <= total, name)
        ranges.append((at, at + length, name.startswith("dfly.")))
        if name.startswith("dfly."):
            key = name[5:]
            require(key not in result and 1 <= n <= 2, name)
            sections = []
            end = at
            for j in range(first, first + n):
                pos, width = struct.unpack_from("<QQ", head, planes + 16 * j)
                require(width and end <= pos and pos + width <= at + length, name)
                sections.append((pos, width))
                end = pos + width
            result[key] = sections
    # Never let a replacement alias a trunk tensor or another draft entry.
    any_end = draft_end = 0
    for lo, hi, draft in sorted(ranges):
        require(lo >= (any_end if draft else draft_end), "overlapping draft tensors")
        any_end = max(any_end, hi)
        if draft:
            draft_end = hi
    require(len(result) == 87, "DFly directory")
    return result


def tensors(path, expected=None):
    widths = {"I32": 4, "I64": 8, "BF16": 2, "F8_E4M3": 1}
    with path.open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        require(0 < size < 16 << 20, "tensor header length")
        header = json.loads(f.read(size))
        descriptors = {}
        end = os.fstat(f.fileno()).st_size - 8 - size
        for name, desc in header.items():
            if name == "__metadata__":
                continue
            dtype, shape = desc["dtype"], desc["shape"]
            lo, hi = desc["data_offsets"]
            require(name.startswith("model.dfly_layers.") and dtype in widths and
                    all(type(n) is int and n > 0 for n in shape), name)
            require(0 <= lo < hi <= end and hi - lo == math.prod(shape) * widths[dtype], name)
            descriptors[name] = (dtype, shape)
        require(len(descriptors) == 131, "tensor count")
        require(expected is None or expected == descriptors, "draft names, shapes or dtypes")
        data = {}
        cursor = 0
        for name in sorted(descriptors, key=lambda k: header[k]["data_offsets"][0]):
            lo, hi = header[name]["data_offsets"]
            require(cursor == lo, "tensor offsets")
            data[name.removeprefix("model.dfly_layers.")] = f.read(hi - lo)
            cursor = hi
        require(cursor == end and f.tell() == size + 8 + end, "tensor payload")
        return descriptors, data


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
        spec, weights = tensors(reference)
        base = convert(weights)
        del weights
        check(src, entries, base)
        new = convert(tensors(candidate, spec)[1])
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
    require(shutil.disk_usage(output.parent).free > src.seek(0, os.SEEK_END), "free space")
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
