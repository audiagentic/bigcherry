"""HY01 lab plugins. Build against a BC-composed Radiance 2.14.0 source tree."""

import argparse
import concurrent.futures
import os
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parents[2] / "engines/radiance"
UNITS = {
    "ihc_bf16": ("ihc_pre", "ihc_post", "gate_mul"),
    "engram_bf16": ("engram_ids", "engram_ids_multi", "engram_norm", "engram_gate"),
    "mla_kv_bf16": ("mla_project_kv", "mla_kv_split"),
    "mla_sink": ("mla_attn_paged_sink", "mla_attn_sel_sink"),
    "attn_kv_sink_h256": ("attn_kv_sink",),
    "idx_score_bf16": ("idx_score",),
    "idx_pool_gated_f32": ("idx_pool_gated",),
}


def registry(source):
    """Retain upstream tuning, constraints, schema and ABI declarations for the selected rows."""
    prefix, body = source.split("static const RadKernelInfo kKernels[] = {")
    prefix = prefix.split("/* BigCherry KV row registry:")[0]
    rows = []
    for ops in UNITS.values():
        for op in ops:
            pattern = r'^\{ "[^"]+", "' + op + r'", [\s\S]*? \},'
            (row,) = re.findall(pattern, body, re.MULTILINE)
            rows.append(row)
    exports = body[
        body.index("const void** r4d_dispatch_log") : body.index("/* libr4d declines")
    ]
    schemas = body[body.index("static const RadKernelSchemaSubset& plugin_schemas") :]
    schemas = schemas[: schemas.index("/* ====")]
    return (
        prefix
        + "static const RadKernelInfo kKernels[] = {\n"
        + "\n".join(rows)
        + """
};
static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL, "libhy41_gfx11", "0.1.0", "HY01 gfx1100 trial", "gfx1100"
};
"""
        + exports
        + schemas
        + """
extern "C" int rad_kernel_count() { return sizeof(kKernels) / sizeof(*kKernels); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return i >= 0 && i < rad_kernel_count() ? kKernels + i : nullptr;
}
"""
    )


def build(src, out, jobs, verification=None):
    if (
        not (src / "abi/rad_builder.h").is_file()
        or "rad_weight_shard_span" not in (src / "abi/rad_builder.h").read_text()
    ):
        raise ValueError("expected BC-composed source with explicit weight spans")
    out.mkdir(parents=True, exist_ok=False)
    r4 = src / "libr4d"
    flags = [f"-ffile-prefix-map={src.parent}=.", f"-ffile-prefix-map={HERE}=lab", "-O2", "-ffunction-sections", "-fdata-sections", "-fPIC"]
    includes = [
        "-I" + str(p)
        for p in (
            src / "abi",
            src / "kernelcommon",
            r4,
            src / "libquant",
            ENGINE / "shim",
            src,
        )
    ]

    def run(*args):
        subprocess.run(args, cwd=out, check=True)

    # Keep all patched sources and products outside the shared composed tree.
    arch = src / "arch/hyv4flash"
    for name in ("hyv4flash.cpp", "hyv4flash_attn.h", "hyv4flash_moe.h", "hyv4flash_dfly.h"):
        (out / name).write_bytes((arch / name).read_bytes())
    (out / "arch").symlink_to(src / "arch/common", target_is_directory=True)
    (out / "hy_moe_q.h").write_bytes((out / "arch/rad_block_moe_q.h").read_bytes())
    run("git", "apply", HERE / "architecture.patch")
    run("git", "apply", HERE / "attention.patch")
    if verification:
        # Compare both fixed-depth DFly implementations on the same route policy.
        run("git", "apply", HERE / "projection/verify24.patch")
        if verification == "solo":
            run("git", "apply", HERE / "projection/solo.patch")
            run("git", "apply", HERE / "projection/short-prompt.patch")
    else:
        run("git", "apply", HERE / "verify/block.patch")
        run("git", "apply", HERE / "projection/gate.patch")
    moe = ENGINE / "components/moe-remote/engine"
    arch_includes = [
        moe / part for part in (".", "abi", "core", "core/place", "arch/common")
    ]
    arch_includes.extend(
        [out, src / "arch/common", src / "abi", arch, src, Path(os.environ["ROCM_PATH"]) / "include"]
    )
    run(
        os.environ.get("CXX", "c++"),
        "-std=c++20",
        "-O2",
        "-DNDEBUG",
        f"-ffile-prefix-map={HERE}=lab", f"-ffile-prefix-map={src.parent}=.",
        "-shared",
        "-fPIC",
        "-include", HERE / "fourth.h",
        "-include", HERE / "attention.h",
        *["-I" + str(p) for p in arch_includes],
        "hyv4flash.cpp",
        "-o",
        "hyv4flash.so",
    )

    if jobs == 0:
        return

    def compile_unit(unit):
        name = "r4d_" + unit + ".hip"
        if unit == "mla_sink":
            # gfx11 counts scalar memory operations together with LDS operations.
            original = (r4 / name).read_text()
            if original.count("s_wait_kmcnt 0x0") != 1:
                raise ValueError("upstream scalar wait changed")
            # Single-buffer attention keeps an explicit barrier between reads and reuse.
            original = original.replace(
                "kb_eff = prefill_unsplit ? 1 : kb_in;", "kb_eff = 1;"
            )
            (out / name).write_text(
                original.replace("s_wait_kmcnt 0x0", "s_waitcnt lgkmcnt(0)")
            )
        wrapper = unit + ".hip"
        (out / wrapper).write_text(
            '#include <hip/hip_runtime.h>\n#include "bc_gfx11_compat.h"\n'
            f'#include "{name}"\n'
        )
        run(
            "hipcc",
            "-std=c++17",
            *flags,
            "-fvisibility=hidden",
            "--offload-arch=gfx1100",
            *includes,
            "-c",
            wrapper,
            "-o",
            unit + ".o",
        )
        return unit + ".o"

    (out / "plugin.cpp").write_text(registry((r4 / "r4d_rows.cpp").read_text()))
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        objects = list(
            pool.map(compile_unit, ["mla_sink", *sorted(set(UNITS) - {"mla_sink"})])
        )
    for unit in ("plugin.cpp", r4 / "r4d_shapes.cpp"):
        run(os.environ.get("CXX", "c++"), "-std=c++20", *flags, *includes, "-c", unit)
    (out / "exports.map").write_text(
        "{global: rad_kernel_*; rad_plugin_*; local: *;};\n"
    )
    run(
        "hipcc",
        "-shared",
        "-Wl,--gc-sections,--no-undefined,--version-script=exports.map",
        "-o",
        "libhy41_gfx11.so",
        "plugin.o",
        "r4d_shapes.o",
        *objects,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, choices=range(9), default=6)
    parser.add_argument("--verification", choices=("pair", "solo"),
                        help="build a fixed-depth lab variant with wide expert verification")
    args = parser.parse_args()
    build(args.source.resolve(), args.output.resolve(), args.jobs, args.verification)
