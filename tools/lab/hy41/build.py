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


def build(src, out, jobs, owner=0, overlap=False, switch_at=None, occupancy=False, dfly=False, prefetch=False, draft_pair=False, fourth=False, fourth_rows=8, draft_local=False):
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
    for name in ("hyv4flash.cpp", "hyv4flash_attn.h", "hyv4flash_moe.h"):
        (out / name).write_bytes((arch / name).read_bytes())
    run("git", "apply", "-p3", HERE / "tp3.patch")
    if owner or fourth:
        run("git", "apply", HERE / "owner.patch")
        header = out / "hyv4flash_moe.h"
        code = header.read_text()
        # All parts of the integrated path use the same validated ranges.
        start = "hy41_split::current().edge[s.rank]" if fourth else f"{512 - 2 * owner} + {owner} * (s.rank-1)"
        width = "hy41_split::current().width(s.rank)" if fourth else f"s.rank == 0 ? {512 - 2 * owner} : {owner}"
        for anchor, replacement, expected in (
            ("104 + 204 * (s.rank-1)", start, 2),
            ("s.rank == 0 ? 104 : 204", width, 1),
        ):
            if code.count(anchor) != expected:
                raise ValueError("expert ownership anchor drift")
            code = code.replace(anchor, replacement)
        if overlap:
            old = "                moe.step(c, batch);\n                shared.step(c, xf, w.sout, T);"
            if code.count(old) != 1:
                raise ValueError("shared arm anchor drift")
            code = code.replace(old, """                if (T <= moe.c.rows) {
                    // Publish to the tail, enqueue independent dense work, then wait
                    // only at the native gather. Shared scratch is marked concurrent.
                    static std::atomic<unsigned> started{0};
                    const unsigned bit = 1u << moe.g.rank;
                    if (!(started.load(std::memory_order_relaxed) & bit) &&
                        !(started.fetch_or(bit) & bit))
                        std::fprintf(stderr, "ENG33 shared before merge rank=%d layer=%d rows=%lld\\n",
                                     moe.g.rank, layer, (long long)T);
                    moe.step_route(c, batch);
                    shared.step(c, xf, w.sout, T);
                    moe.step_experts(c, batch);
                } else {
                    moe.step(c, batch);
                    shared.step(c, xf, w.sout, T);
                }""")
        if fourth:
            check = "s.n_expert_r = hy41_split::current().width(s.rank);"
            if code.count(check) != 1:
                raise ValueError("missing expert split admission")
            code = code.replace(check, "if (!hy41_split::current().valid()) return RAD_E_INVAL; " + check)
        header.write_text(code)
    (out / "arch").symlink_to(src / "arch/common", target_is_directory=True)
    if prefetch:
        run("git", "apply", "--include=hyv4flash.cpp", HERE / "prefetch.patch")
    if dfly:
        (out / "hyv4flash_dfly.h").write_bytes((arch / "hyv4flash_dfly.h").read_bytes())
        run("git", "apply", HERE / "dfly.patch")
        if draft_pair:
            run("git", "apply", HERE / "draft_pair.patch")
            if draft_local:
                run("git", "apply", HERE / "draft_local.patch")
    if fourth:
        from fourth import inject
        inject(out, fourth_rows)
    if switch_at is not None:
        from adapt import adapt
        adapt(out, switch_at, occupancy)
    moe = ENGINE / "components/moe-remote/engine"
    arch_includes = [
        moe / part for part in (".", "abi", "core", "core/place", "arch/common")
    ]
    arch_includes.extend(
        [out, src / "arch/common", src / "abi", arch, src, Path(os.environ["ROCM_PATH"]) / "include"]
    )
    run(
        "c++",
        "-std=c++20",
        "-O2",
        "-DNDEBUG",
        "-shared",
        "-fPIC",
        *(["-include", HERE / "hy41_split.h"] if fourth else []),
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
        run("c++", "-std=c++20", *flags, *includes, "-c", unit)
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
    parser.add_argument("--owner", type=int, choices=(164, 172, 184, 192, 204), default=0,
                        help="Single-owner TP3 trunk, experts per XTX")
    parser.add_argument("--overlap", action="store_true")
    parser.add_argument("--switch-at", type=int, help="Lab only, switch expert owners at this position")
    parser.add_argument("--occupancy", action="store_true", help="Use held KV MiB instead of position")
    parser.add_argument("--dfly", action="store_true", help="Split DFly FFN with rank-zero attention")
    parser.add_argument("--prefetch", action="store_true", help="Probe the TP3 next-layer prefetch")
    draft = parser.add_mutually_exclusive_group()
    draft.add_argument("--draft-pair", action="store_true", help="Use ranks 1 and 2 for draft projections")
    draft.add_argument("--draft-local", action="store_true", help="Keep the draft layers on the attention owner")
    parser.add_argument("--fourth", action="store_true", help="In-process expert-only device")
    parser.add_argument("--fourth-rows", type=int, choices=(8, 24, 1024), default=8)
    args = parser.parse_args()
    if args.draft_local:
        if not args.fourth:
            parser.error("--draft-local requires the fixed four-device layout")
        # Start with the split build's rank-zero attention and explicit draft spans.
        args.draft_pair = True
    if args.fourth_rows != 8 and not args.fourth:
        parser.error("--fourth-rows requires --fourth")
    if args.fourth and (not args.draft_pair or args.owner not in (0, 172)):
        parser.error("--fourth requires the projection pair, with expert ranges supplied at launch")
    if args.draft_pair and not args.dfly:
        parser.error("--draft-pair requires --dfly")
    if args.owner in (164, 184) and not args.draft_pair:
        parser.error("--owner 164 or 184 is for the draft pair trial only")
    if args.prefetch and ((args.dfly and not args.fourth) or args.owner != 172 or args.overlap or args.switch_at is not None):
        parser.error("--prefetch requires the fixed --owner 172 trunk")
    allowed = (164, 172, 184, 192) if args.draft_pair else (172,)
    if args.dfly and ((not args.fourth and args.owner not in allowed) or args.overlap or args.switch_at is not None):
        parser.error("--dfly requires fixed expert ranges and no overlap")
    if args.occupancy and args.switch_at is None:
        parser.error("--occupancy needs a switch threshold")
    if args.switch_at is not None and (args.owner != 172 or args.overlap):
        parser.error("--switch-at requires --owner 172 without overlap")
    if args.overlap and not args.owner:
        parser.error("--overlap requires --owner")
    build(args.source.resolve(), args.output.resolve(), args.jobs, args.owner, args.overlap, args.switch_at, args.occupancy, args.dfly, args.prefetch, args.draft_pair, args.fourth, args.fourth_rows, args.draft_local)
