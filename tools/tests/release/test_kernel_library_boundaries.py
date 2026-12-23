"""KSR06: check declared plugin builds and source dependencies without loading a GPU library."""

import re
import tomllib
from collections import Counter
from pathlib import Path

from bigcherry.core.paths import REPO_ROOT

ROOT = REPO_ROOT / "engines/radiance"
COMPONENTS = ROOT / "components"
SHIM = ROOT / "shim"
SHARED = COMPONENTS / "kernel-shared"

# The mailbox compiles for every helper card, beyond the engine ranks in component.toml.
KNOWN_MULTI = {"libr3moe.so": {"gfx1030", "gfx1100", "gfx1201"}}

# The upstream directory each -bc library may include from: its own card's (library rule 3). The include must name
# the directory ("libr3d/x.hip"), so the guard decides from the text; a bare name stays a listed crossing.
OWN_UPSTREAM = {"libr2d-bc": "libr2d", "libr3d-bc": "libr3d", "libr4d-bc": "libr4d"}

# Remove entries as the shared W4 code, helper settings and compatibility wrappers move.
# Count occurrences too: another generated wrapper can add the same edge in the same file.
KNOWN = Counter(
    {
        "kernel-shared/iqr/bc_iqr_gemm.hip -> shim/bc_gfx11_i8.h": 1,
        "libr2d-bc/CMakeLists.txt -> -include r3_compat.h": 2,
        "libr2d-bc/CMakeLists.txt -> libr3d-bc/r4d_cfg.cpp": 1,
        "libr2d-bc/CMakeLists.txt -> libr4d-bc/registry.cpp": 1,
        "libr2d-bc/CMakeLists.txt -> libr4d-bc/shapes.cpp": 1,
        "libr2d-bc/CMakeLists.txt -> shim/bc_helper_config.cpp": 1,
        "libr2d-bc/CMakeLists.txt -> shim/r3_groups.cmake": 1,
        "libr2d-bc/CMakeLists.txt -> wrapper/r4d_moe.hip": 1,
        "libr2d-bc/nck_mx.cmake -> -include r3_compat.h": 1,
        "libr2d-bc/nck_mx.cmake -> wrapper/${unit}.hip": 1,
        "libr2d-bc/nck_mx_rows.h -> shim/bc_nck_mx.h": 1,
        "libr2d-bc/r2_i8_tile_test.hip -> shim/r3_compat.h": 1,
        "libr2d-bc/r2_w4_gemv_launch.h -> moe-remote/moe_w4_gemv_rows.h": 1,
        "libr2d-bc/r2_w4_rows.hip -> moe-remote/moe_w4_decode.h": 1,
        "libr2d-bc/r2_w4_rows.hip -> moe-remote/moe_w4_gemv_rows.h": 1,
        "libr2d-bc/r2_w4_rows_contract.h -> moe-remote/w4_gemv_bands.h": 1,
        "libr2d/CMakeLists.txt -> libgeneric-gfx11/bc_generic.cmake": 1,
        "libr3d-bc/CMakeLists.txt -> ../r4d-src/${src}.hip": 2,
        "libr3d-bc/CMakeLists.txt -> ../r4d-src/${u}.hip": 3,
        "libr3d-bc/CMakeLists.txt -> ../r4d-src/r4d_attn_paged_${geo}.hip": 1,
        "libr3d-bc/CMakeLists.txt -> ../r4d-src/r4d_attn_paged_gqa8.hip": 1,
        "libr3d-bc/CMakeLists.txt -> ../r4d-src/r4d_attn_paged_h128_gqa16.hip": 1,
        "libr3d-bc/CMakeLists.txt -> ../r4d-src/r4d_attn_paged_h256_gqa6.hip": 1,
        "libr3d-bc/CMakeLists.txt -> ../r4d-src/r4d_attn_paged_h256_gqa8_bs4.hip": 1,
        "libr3d-bc/CMakeLists.txt -> ../r4d-src/r4d_attn_paged_window.hip": 1,
        "libr3d-bc/CMakeLists.txt -> ../r4d-src/r4d_attn_qsa_pair_i8.hip": 1,
        "libr3d-bc/CMakeLists.txt -> ../r4d-src/r4d_fused_quant.hip": 1,
        "libr3d-bc/CMakeLists.txt -> ../r4d-src/r4d_gdp.hip": 1,
        "libr3d-bc/CMakeLists.txt -> ../r4d-src/r4d_gemm_i8a8.hip": 1,
        "libr3d-bc/CMakeLists.txt -> ../r4d-src/r4d_keyed.hip": 1,
        "libr3d-bc/CMakeLists.txt -> ../r4d-src/r4d_logits_gemm_i8.hip": 1,
        "libr3d-bc/CMakeLists.txt -> ../r4d-src/r4d_moe.hip": 1,
        "libr3d-bc/CMakeLists.txt -> ../r4d-src/r4d_moe_iqr.hip": 1,
        "libr3d-bc/CMakeLists.txt -> libr2d-bc/r2_w4_rows_contract.cpp": 1,
        "libr3d-bc/CMakeLists.txt -> shim/bc_attn_fp8_f16.h": 7,
        "libr3d-bc/CMakeLists.txt -> shim/bc_attn_native.h": 7,
        "libr3d-bc/CMakeLists.txt -> shim/bc_gfx11_attn.h": 9,
        "libr3d-bc/CMakeLists.txt -> shim/bc_gfx11_compat.h": 17,
        "libr3d-bc/CMakeLists.txt -> shim/bc_gfx11_fp8.h": 14,
        "libr3d-bc/CMakeLists.txt -> shim/bc_gfx11_i8.h": 16,
        "libr3d-bc/CMakeLists.txt -> shim/bc_helper_config.cpp": 1,
        "libr3d-bc/CMakeLists.txt -> shim/bc_moe_native.h": 1,
        "libr3d-bc/CMakeLists.txt -> shim/nck_mx_shape.cmake": 1,
        "libr3d-bc/fuse.cpp -> wrapper/r4d_fuse.cpp": 1,
        "libr3d-bc/had_quant_act_fp8.hip -> shim/bc_gfx11_attn.h": 1,
        "libr3d-bc/had_quant_act_fp8.hip -> shim/bc_gfx11_compat.h": 1,
        "libr3d-bc/had_quant_act_fp8.hip -> shim/bc_gfx11_fp8.h": 1,
        "libr3d-bc/had_quant_act_fp8.hip -> shim/bc_gfx11_i8.h": 1,
        "libr3d-bc/had_quant_act_fp8.hip -> wrapper/r4d_quant_act_fp8.hip": 1,
        "libr3d-bc/harness/attn_bytes.cpp -> serving/bc_engine_settings.h": 1,
        "libr3d-bc/hc_layout.cpp -> wrapper/r4d_fp8_layout.cpp": 1,
        "libr3d-bc/hc_read.hip -> shim/bc_gfx11_compat.h": 1,
        "libr3d-bc/hc_shapes.cpp -> wrapper/r4d_shapes.cpp": 1,
        "libr3d-bc/layout.cpp -> wrapper/halo_fp8_layout.cpp": 1,
        "libr3d-bc/native/r4d_attn_paged_gqa8.hip.rw -> serving/bc_engine_settings.h": 1,
        "libr3d-bc/native/r4d_attn_paged_h256_gqa6.hip.rw -> serving/bc_engine_settings.h": 1,
        "libr3d-bc/native/r4d_attn_paged_window.hip.rw -> serving/bc_engine_settings.h": 1,
        "libr3d-bc/nck_rows.h -> shim/bc_nck_mx.h": 1,
        "libr3d-bc/r3_moe_settings.h -> serving/bc_engine_settings.h": 1,
        "libr3d-bc/r3_moe_settings.h -> shim/bc_helper_config.h": 1,
        "libr3d-bc/w4_gemv_row.hip -> libr2d-bc/r2_w4_gemv_launch.h": 1,
        "libr4d-bc/CMakeLists.txt -> libr2d-bc/r2_w4_rows_contract.cpp": 1,
        "libr4d-bc/CMakeLists.txt -> shim/bc_helper_config.cpp": 1,
        "libr4d-bc/CMakeLists.txt -> shim/r3_groups.cmake": 1,
        "libr4d-bc/CMakeLists.txt -> wrapper/r4d_moe.hip": 1,
        "libr4d-bc/had_quant_act_fp8.hip -> shim/bc_gfx11_attn.h": 1,
        "libr4d-bc/had_quant_act_fp8.hip -> shim/bc_gfx11_compat.h": 1,
        "libr4d-bc/had_quant_act_fp8.hip -> shim/bc_gfx11_fp8.h": 1,
        "libr4d-bc/had_quant_act_fp8.hip -> shim/bc_gfx11_i8.h": 1,
        "libr4d-bc/had_quant_act_fp8.hip -> wrapper/r4d_quant_act_fp8.hip": 1,
        "libr4d-bc/shapes.cpp -> wrapper/r4d_shapes.cpp": 1,
        "libr4d-bc/w4_gemv_row.hip -> libr2d-bc/r2_w4_gemv_launch.h": 1,
        "moe-remote/CMakeLists.txt -> serving/bc_experts.cmake": 1,
        "moe-remote/CMakeLists.txt -> serving/bc_serving_v2.cmake": 1,
        "moe-remote/helper_plugin_fixture.cpp -> libr3d-bc/r3_moe_settings.h": 1,
        "moe-remote/helper_plugin_fixture.cpp -> shim/bc_helper_config.h": 1,
        "moe-remote/helper_plugin_mock.cpp -> shim/bc_helper_config.h": 1,
        "moe-remote/helper_settings_test.cpp -> serving/v2/helper_settings.h": 1,
        "moe-remote/moe_mailbox_ops.hip -> serving/bc_engine_settings.h": 1,
        "moe-remote/moe_remote_hook.cpp -> serving/bc_engine_settings.h": 1,
        "moe-remote/worker_container.h -> serving/experts.h": 1,
        "moe-remote/worker_plugin_config.h -> serving/v2/helper_settings.h": 1,
        "moe-remote/worker_plugin_config.h -> shim/bc_helper_config.h": 1,
        "moe-remote/worker_settings.h -> serving/v2/helper_settings.h": 1,
        "moe-remote/worker_slot_pool_test.cpp -> serving/experts.h": 1,
    }
)


def targets(directory):
    """Resolve the target declarations used by the component CMake builds."""
    cmake = (directory / "CMakeLists.txt").read_text()
    cards = set(
        re.findall(
            r"^  (gfx[0-9a-f]+):$", (ROOT / "archs.yaml").read_text(), re.MULTILINE
        )
    )
    values = {"arch_targets": ";".join(sorted(cards))}
    for name, value in re.findall(r'(?m)^\s*set\((\w+_TARGETS)\s+"?([^")]+)', cmake):
        values[name] = value.split(" CACHE ")[0].strip()
    declarations = re.findall(r"(?m)^\s*GPU_TARGETS\s+([^)\n]+)", cmake)
    if "RAD_GPU_TARGETS" in values:
        declarations.append(values["RAD_GPU_TARGETS"])
    assert declarations, f"Unknown GPU target declaration in {directory}"
    raw = " ".join(declarations)
    for name in ("R3_TARGETS", "R3MOE_TARGETS", "arch_targets"):
        raw = raw.replace("${" + name + "}", values.get(name, "unknown"))
    arches = set(re.split(r'[";\s]+', raw)) - {""}
    assert arches and arches <= cards, (directory, raw)
    return arches


def references(path):
    """Read literal includes and the local directory aliases used for compiled sources."""
    text = path.read_text()
    cmake = path.suffix == ".cmake" or path.name == "CMakeLists.txt"
    if cmake:
        text = re.sub(r"(?m)^\s*#.*$", "", text).replace(r"\"", '"')
        text = re.sub(r"\$\{CMAKE_CURRENT_(?:SOURCE|LIST)_DIR\}/", "", text)
        for var, base in re.findall(r'set\((\w+)\s+"?(\.\./[^"\s)]+)', text):
            text = text.replace("${" + var + "}/", base + "/")
        for header in re.findall(r'-include[;\s]+([^;"\s)]+)', text):
            yield "-include " + header
        # Remove generated include directives before looking for standalone sources.
        plain = re.sub(r'#\s*include\s*["<][^">]+[">]', "", text)
        yield from re.findall(r'(\.\./[^\s;"()]+?\.(?:hip|cpp|cc|c|cmake))\b', plain)
    else:
        text = "\n".join(
            line for line in text.splitlines() if line.lstrip().startswith("#")
        )
    yield from re.findall(r'#\s*include\s*["<]([^">]+)[">]', text)


def dependencies(directory):
    # Include paths can expose sibling headers by basename alone.
    headers = {}
    for header in COMPONENTS.glob("*/*.h*"):
        if header.suffix in {".h", ".hpp"}:
            headers.setdefault(header.name, []).append(header)
    for path in directory.rglob("*"):
        if path.name != "CMakeLists.txt" and path.suffix not in {
            ".hip",
            ".cpp",
            ".h",
            ".hpp",
            ".cc",
            ".c",
            ".cuh",
            ".cmake",
            ".rw",
            ".inc",
        }:
            continue
        for ref in references(path):
            upstream = re.match(r"(libr[234]d)/", ref)
            if upstream:
                if upstream.group(1) != OWN_UPSTREAM.get(directory.name):
                    yield f"{path.relative_to(COMPONENTS)} -> upstream/{ref}"
                continue
            target = (path.parent / ref).resolve()
            if not target.exists() and ref in headers:
                candidates = headers[ref]
                if any(h.parent == directory for h in candidates):
                    continue
                assert len(candidates) == 1, (path, ref, candidates)
                target = candidates[0]
            if ref.startswith(("-include ", "../r4d-src/")):
                edge = ref
            elif (
                not target.exists()
                and ref.endswith((".hip", ".cpp"))
                and "/" not in ref
            ):
                edge = "wrapper/" + ref
            elif not target.exists() and "/" not in ref and (SHIM / ref).is_file():
                edge = "shim/" + ref
            elif target.is_relative_to(SHIM):
                edge = target.relative_to(ROOT)
            elif target.is_relative_to(COMPONENTS) and not target.is_relative_to(
                directory
            ):
                if target.is_relative_to(SHARED):
                    continue
                edge = target.relative_to(COMPONENTS)
            else:
                continue
            yield f"{path.relative_to(COMPONENTS)} -> {edge}"


def test_kernel_library_boundaries():
    multi = {}
    edges = Counter(dependencies(SHARED))
    for manifest in sorted(COMPONENTS.glob("*/component.toml")):
        spec = tomllib.loads(manifest.read_text())
        plugins = [Path(p).name for p in spec["outputs"] if p.startswith("kernels/")]
        if not plugins:
            continue
        directory = manifest.parent
        arches = targets(directory)
        if directory.name != "moe-remote":
            assert arches == set(spec["targets"]), directory.name
        if len(arches) > 1:
            multi.update(dict.fromkeys(plugins, arches))
        edges.update(dependencies(directory))
    assert multi == KNOWN_MULTI
    assert edges == KNOWN, {"new": edges - KNOWN, "retired": KNOWN - edges}


def test_only_a_named_own_card_directory_is_allowed(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "COMPONENTS", tmp_path)
    directory = tmp_path / "libr3d-bc"
    directory.mkdir()
    (directory / "a.hip").write_text(
        '#include "libr3d/own.hip"\n#include "libr4d/other.hip"\n#include "bare.hip"\n'
    )
    assert sorted(dependencies(directory)) == [
        "libr3d-bc/a.hip -> upstream/libr4d/other.hip",
        "libr3d-bc/a.hip -> wrapper/bare.hip",
    ]
