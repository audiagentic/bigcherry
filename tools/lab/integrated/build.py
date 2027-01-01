"""Build an isolated Qwen4 IQ8R whole-expert experiment from composed 2.14 sources."""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from placement import plan
from schedule import schedule


def insert_once(code, old, new):
    if code.count(old) != 1:
        raise ValueError("architecture anchor drift: " + old)
    return code.replace(old, new)


def build(source, output, split, speed, heat, mode="native"):
    arch = source / "arch/qwen4exp_fp8"
    common = source / "arch/common"
    owner = Path(__file__).resolve().parents[3] / "engines/radiance/components/moe-remote/engine"
    orders = plan(split, speed, heat)
    identity = dict(schedule=mode, split=split, speed=speed, orders=orders)
    key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    text = (arch / "qwen4exp_fp8.cpp").read_text()
    data = ",\n".join("{" + ",".join(map(str, row)) + "}" for row in orders)
    table = f"""
static constexpr int32_t integrated_order[40][256] = {{{data}}};
static constexpr int64_t integrated_capacity[] = {{{','.join(map(str, split))}}};
static constexpr int integrated_world = {len(split)};
static constexpr const char *integrated_key = "{key}";
"""
    text = insert_once(text, "struct Layer {", table + "\nstruct Layer {")
    # A single stable order covers router rows, bias, both matrices and scales.
    # The engine's own allocator and native grouped GEMMs still own the bytes.
    keyline = "        ms.cfg              = m.moecfg;"
    text = insert_once(text, keyline, keyline + r"""
        if (g.world != integrated_world || g.rank < 0 || g.rank >= integrated_world ||
            g.n_layer != 40 || l < 0 || l >= 40 || !ms.cfg.expert_i8 || ms.cfg.calib ||
            ms.cfg.n_expert_all != 256 || ms.cfg.n_expert != integrated_capacity[g.rank] ||
            (g.world > 1 && (!ctx->expert_split || !*ctx->expert_split)) ||
            bc_moe_remote_wanted_upto(bc_moe_remote_of_build(b), g.max_tok))
            return RAD_E_UNSUPPORTED;
        if (l == 0)
            std::fprintf(stderr, "integrated: map=%s rank=%d first=%lld count=%lld\n",
                         integrated_key, g.rank, (long long)ms.cfg.expert_base,
                         (long long)ms.cfg.n_expert);
        ms.cfg.expert_order = integrated_order[l];""")
    text = insert_once(text, "        l.mlp.step(c, batch);", """        if (T <= l.mlp.c.rows) {
            l.mlp.step_route(c, batch);
            l.mlp.step_experts(c, batch);
        } else {
            l.mlp.step(c, batch);
        }""")
    output.mkdir(parents=True, exist_ok=False)
    header = "rad_block_moe_q.h"
    (output / "arch").mkdir()
    for path in common.iterdir():
        if path.name != header:
            (output / "arch" / path.name).symlink_to(path)
    (output / "arch" / header).write_text(schedule((common / header).read_text(), mode))
    cpp = output / "qwen4exp_fp8.cpp"
    cpp.write_text(text)
    includes = [owner, owner/"abi", owner/"core", owner/"core/place", owner/"arch/common",
                output, common, source/"abi", arch, source, Path(os.environ["ROCM_PATH"]) / "include"]
    so = output / "qwen4exp_fp8.so"
    subprocess.run(["c++", "-std=c++20", "-O2", "-DNDEBUG", "-shared", "-fPIC",
                    *("-I" + str(p) for p in includes), str(cpp), "-o", str(so)], check=True)
    identity.update(map_sha256=key, plugin_sha256=hashlib.sha256(so.read_bytes()).hexdigest())
    (output / "plan.json").write_text(json.dumps(identity) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--split", type=int, nargs="+", required=True)
    p.add_argument("--speed", type=int, nargs="+")
    p.add_argument("--heat", type=Path)
    p.add_argument("--schedule", choices=("native", "early", "down", "parallel", "routed", "inline"), default="native")
    a = p.parse_args()
    build(a.source.resolve(), a.output.resolve(), a.split, a.speed or [1]*len(a.split), a.heat, a.schedule)
