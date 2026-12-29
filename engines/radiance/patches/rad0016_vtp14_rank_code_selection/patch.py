"""rad0016 (VTP14 N1): per-rank kernel code eligibility and an explicit ordered rank -> card list.

Radiance v2.9.0 groups automatic device selection by GPU family and checks each library against
all selected devices (an intersection). An explicitly mixed-family tensor-parallel world still
needs each rank to select rows its own card runs.

This patch, inert unless `--rank-devices` is given:
- registry: `set_rank_code_devices(ordered ordinals)` on the engine's registry view, extending upstream's per-view
  device-code filter (rebuild_device_filter_) for explicit ranks: each plugin carries the mask of
  ranks whose card runs its code (the probe or dev_code_runs), fixed when the list is set and never mutated by
  rank threads; a library no rank runs loses its device rows as upstream. The ordinary upstream
  `set_code_devices` retains its all-card intersection.
- selection: `select`/`resolve`/`build_bands` take the rank (from RadBuildCtx.rank through the Builder); a
  device row the rank's card cannot run is refused by name and the next library answers. A question asked
  for no rank gets only rows every rank's card runs.
- engine: `--rank-devices BDF,BDF,...` assigns rank i to the i-th card (stable PCI address, unique, discrete,
  exactly --tp); this list admits card sets crossing GPU families. After declare: the reference-kernel
  gate on every rank (upstream checks rank 0 only), the collectives every rank issues must be the same
  kernels in the same order, and a per-rank receipt (card, arch, libraries, collectives) is logged.
Without `--rank-devices` the engine, registry and selection behave exactly as upstream.

Source-pinned to radiance v2.9.0 (acd90986); every anchor is exact upstream text.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from bigcherry.patcher import Edit, FilePatch

SRC = Path(__file__).resolve().parent / "src"

# The build identity hashes this file's bytes only (patch_implementation_digest), so the src/ files it
# creates are pinned here: a src/ change must update these digests, which changes this file and the build.
SRC_SHA256 = {
    "bc_rank_devices.cpp": "dc61d14169d95ec7910f989ba2a395a662a7e0f355ad5563839fa108dc907038",
    "bc_rank_devices.h": "f0f3ceb08a03929d42ca5bcb0b9101a606356ea3f305854a79baa0f9a3112e69",
    "bc_rank_devices_test.cpp": "c8187f81c3267b1b55ba334ec02d7741b8fbe2f2b2149c77dcbb619194417789",
    "bc_rank_engine.cpp": "5cc3f2de83c1da254d72b35c48ced5640c71571c0ee4ec8572dcaa94a4dd5173",
    "bc_rank_engine.h": "8e3f422affb9a7686e937399bb5e51b17b2997849edc6fa89f893141f7473093",
}


def _src_text(name: str) -> str:
    data = (SRC / name).read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if SRC_SHA256.get(name) != got:
        raise RuntimeError(f"{name}: sha256 {got} is not the pinned {SRC_SHA256.get(name)}; update SRC_SHA256")
    return data.decode("utf-8")


def _edit(id: str, before: str, after: str, *, mode: str = "replace", guard: str, rationale: str = "",
          max_span: int | None = None) -> Edit:
    return Edit(
        id=id,
        anchor=re.escape(before),
        mode=mode,
        text=after,
        guard=re.escape(guard),
        expect_matches=1,
        max_span_lines=max_span or max(6, before.count("\n") + 1),
        rationale=rationale or "VTP14 N1: per-rank kernel code eligibility",
    )


def _created(path: str, source: str, guard: str) -> FilePatch:
    text = _src_text(source)
    return FilePatch(
        path=path,
        create=True,
        description="VTP14 N1 " + source,
        language="none",
        edits=(Edit(
            id="create-" + source.replace(".", "-").replace("_", "-"),
            anchor=r"\A",
            mode="insert_after",
            text=text,
            guard=re.escape(guard),
            max_span_lines=1,
            expect_matches=1,
            rationale="Created files are anchored at the empty upstream file; create=True rejects any collision.",
        ),),
    )


# ---------------------------------------------------------------- core/rad_core.h
RAD_CORE = FilePatch(path="core/rad_core.h", language="none", description="VTP14 N1 config", edits=(
    _edit(
        "n1-config",
        "    int   p2p = RAD_P2P_AUTO;         /* --p2p auto|on|off */\n",
        "    int   p2p = RAD_P2P_AUTO;         /* --p2p auto|on|off */\n"
        "    /* BC_VTP14_N1_CONFIG: --rank-devices, rank i on the i-th card (canonical PCI addresses).\n"
        "     * Empty: radiance's own device choice, one architecture. */\n"
        "    std::vector<std::string> rank_devices;\n"
        "    /* --tp-wire-unvalidated: allow the lossy wire across --rank-devices ranks it is not validated on\n"
        "     * (lab diagnosis of the TP3 tiered-int8 fault only). */\n"
        "    bool tp_wire_unvalidated = false;\n",
        guard="BC_VTP14_N1_CONFIG",
    ),
))

# ---------------------------------------------------------------- core/plugin/registry.h
REGISTRY_H = FilePatch(path="core/plugin/registry.h", language="none", description="VTP14 N1 registry API", edits=(
    _edit(
        "n1-set-devices",
        '    void set_code_device(int device);\n'
        '    void set_code_devices(const std::vector<int>& devices);\n'
        '    int  code_device() const { return code_device_; }',
        '    void set_code_device(int device);\n'
        '    void set_code_devices(const std::vector<int>& devices);\n'
        '    int  code_device() const { return code_device_; }\n'
        "    /* BC_VTP14_N1_DEVICE_LIST: unlike upstream's all-device intersection,\n"
        '     * this explicit rank list permits a library on any rank that runs its code.\n'
        '     * A device row is offered only to such ranks. Reject empty, repeated,\n'
        '     * negative and over-32-rank lists before changing the registry. */\n'
        '    int set_rank_code_devices(const std::vector<int>& devices);\n'
        '    const std::vector<int>& code_devices() const { return code_devices_; }\n'
        '    uint32_t rank_bits(int rank) const;\n'
        '    uint32_t row_rank_mask(const KernelRow& r) const;',
        guard="BC_VTP14_N1_DEVICE_LIST",
    ),
    _edit(
        "n1-select-rank",
        "    const KernelRow* select(std::string_view op, const Geometry& g, int domain,\n"
        "                            SelectionTrace* why = nullptr, bool record = true,\n"
        "                            const RowFilter* accept = nullptr);",
        "    const KernelRow* select(std::string_view op, const Geometry& g, int domain,\n"
        "                            SelectionTrace* why = nullptr, bool record = true,\n"
        "                            const RowFilter* accept = nullptr,\n"
        "                            int rank = -1); /* BC_VTP14_N1_SELECT_RANK */",
        guard="BC_VTP14_N1_SELECT_RANK",
    ),
    _edit(
        "n1-resolve-rank",
        "    Resolved resolve(std::string_view op, const Geometry& g, int domain, SelectionTrace* why = nullptr,\n"
        "                     const RowFilter* accept = nullptr, bool record = true);",
        "    Resolved resolve(std::string_view op, const Geometry& g, int domain, SelectionTrace* why = nullptr,\n"
        "                     const RowFilter* accept = nullptr, bool record = true,\n"
        "                     int rank = -1); /* BC_VTP14_N1_RESOLVE_RANK */\n"
        "    // A rank in the old sixth slot must not silently convert to record.\n"
        "    Resolved resolve(std::string_view, const Geometry&, int, SelectionTrace*, const RowFilter*, int) = delete;",
        guard="BC_VTP14_N1_RESOLVE_RANK",
    ),
    _edit(
        "n1-bands-rank",
        "    std::vector<Band> build_bands(std::string_view op, std::string_view ranged_key,\n"
        "                                  int64_t lo, int64_t hi, const Geometry& base,\n"
        "                                  const RowFilter* accept = nullptr);",
        "    std::vector<Band> build_bands(std::string_view op, std::string_view ranged_key,\n"
        "                                  int64_t lo, int64_t hi, const Geometry& base,\n"
        "                                  const RowFilter* accept = nullptr,\n"
        "                                  int rank = -1); /* BC_VTP14_N1_BANDS_RANK */",
        guard="BC_VTP14_N1_BANDS_RANK",
    ),
    _edit(
        "n1-storage",
        '    std::vector<int8_t> plugin_runs_;\n'
        '    bool      device_filter_active_ = false;',
        '    std::vector<int8_t> plugin_runs_;\n'
        '    /* BC_VTP14_N1_STORAGE: rank masks only for the explicit rank-code path.\n'
        "     * Upstream's ordinary multi-card filter remains an intersection. */\n"
        '    bool rank_code_filter_ = false;\n'
        '    std::vector<uint32_t> plugin_rank_mask_;\n'
        '    bool      device_filter_active_ = false;',
        guard="BC_VTP14_N1_STORAGE",
    ),
    _edit(
        "n1-plugin-mask-decl",
        "    bool probe_plugin_device_(const Plugin& p, int device, std::string* why) const;",
        "    bool probe_plugin_device_(const Plugin& p, int device, std::string* why) const;\n"
        "    /* BC_VTP14_N1_PLUGIN_MASK: the ranks whose card runs `p`'s device code; `why` names the ranks that\n"
        "     * do not (also when the mask is not empty). */\n"
        "    uint32_t rank_plugin_mask(const Plugin& p, std::string* why) const;",
        guard="BC_VTP14_N1_PLUGIN_MASK",
    ),
))

# ---------------------------------------------------------------- core/plugin/loader.cpp
# v2.9.0 filters a list of devices by their intersection. Explicit rank-code selection instead
# carries the eligible ranks as a mask, and keeps a plugin when at least one rank runs it.
LOADER = FilePatch(path="core/plugin/loader.cpp", language="none", description="VTP14 N1 per-rank code masks", edits=(
    _edit(
        "n1-filter-reset",
        '    if (code_devices_.empty()) return;\n'
        '\n'
        '    plugin_runs_.assign(set_->plugins.size(), 1);\n',
        '    plugin_rank_mask_.clear();\n'
        '    if (code_devices_.empty()) return;\n'
        '\n'
        '    plugin_runs_.assign(set_->plugins.size(), 1);\n'
        '    plugin_rank_mask_.assign(set_->plugins.size(), ~0u); /* BC_VTP14_N1_FILTER_RESET */\n',
        guard="BC_VTP14_N1_FILTER_RESET",
        max_span=8,
    ),
    _edit(
        "n1-filter-probe",
        '        for (int dev : code_devices_) {\n'
        '            why.clear();\n'
        '            if (!probe_plugin_device_(p, dev, &why)) {\n'
        '                failed_dev = dev;\n'
        '                break;\n'
        '            }\n'
        '        }\n',
        '        if (rank_code_filter_) { /* BC_VTP14_N1_FILTER_PROBE */\n'
        '            plugin_rank_mask_[i] = rank_plugin_mask(p, &why);\n'
        '            if (!plugin_rank_mask_[i]) {\n'
        '                failed_dev = code_device_;\n'
        '            } else if (log_absent && !why.empty()) {\n'
        '                RAD_INFO("kernel plugin \'%s\': its device kernels are offered only to the ranks whose "\n'
        '                         "cards run them; not to %s", p.name.c_str(), why.c_str());\n'
        '            }\n'
        '        } else {\n'
        '            for (int dev : code_devices_) {\n'
        '                why.clear();\n'
        '                if (!probe_plugin_device_(p, dev, &why)) {\n'
        '                    failed_dev = dev;\n'
        '                    break;\n'
        '                }\n'
        '            }\n'
        '        }\n',
        guard="BC_VTP14_N1_FILTER_PROBE",
        max_span=10,
    ),
    _edit(
        "n1-commit-probe",
        '        for (int dev : code_devices_) {\n'
        '            if (!probe_plugin_device_(set_->plugins[new_idx], dev, &why)) {\n'
        '                failed_dev = dev;\n'
        '                break;\n'
        '            }\n'
        '        }\n',
        '        if (rank_code_filter_) { /* BC_VTP14_N1_COMMIT_PROBE */\n'
        '            if (!rank_plugin_mask(set_->plugins[new_idx], &why))\n'
        '                failed_dev = code_device_;\n'
        '        } else {\n'
        '            for (int dev : code_devices_) {\n'
        '                if (!probe_plugin_device_(set_->plugins[new_idx], dev, &why)) {\n'
        '                    failed_dev = dev;\n'
        '                    break;\n'
        '                }\n'
        '            }\n'
        '        }\n',
        guard="BC_VTP14_N1_COMMIT_PROBE",
        max_span=10,
    ),
    _edit(
        "n1-set-device-reset",
        'void Registry::set_code_devices(const std::vector<int>& devices) {\n'
        '    std::vector<int> clean;',
        'void Registry::set_code_devices(const std::vector<int>& devices) {\n'
        "    rank_code_filter_ = false; /* BC_VTP14_N1_SET_DEVICE: preserve upstream's intersection */\n"
        '    std::vector<int> clean;',
        guard="BC_VTP14_N1_SET_DEVICE",
        max_span=4,
    ),
    _edit(
        "n1-share-devices",
        '    r->code_device_ = code_device_;\n'
        '    r->code_devices_ = code_devices_;\n',
        '    r->code_device_ = code_device_;\n'
        '    r->code_devices_ = code_devices_;\n'
        '    r->rank_code_filter_ = rank_code_filter_; /* BC_VTP14_N1_SHARE */\n',
        guard="BC_VTP14_N1_SHARE",
        max_span=4,
    ),
    _edit(
        "n1-close-devices",
        '    code_device_ = -1;\n'
        '    code_devices_.clear();\n'
        '    plugin_runs_.clear();\n',
        '    code_device_ = -1;\n'
        '    code_devices_.clear();\n'
        '    rank_code_filter_ = false; /* BC_VTP14_N1_CLOSE */\n'
        '    plugin_rank_mask_.clear();\n'
        '    plugin_runs_.clear();\n',
        guard="BC_VTP14_N1_CLOSE",
        max_span=5,
    ),
))

# ---------------------------------------------------------------- core/plugin/select.cpp
SELECT = FilePatch(path="core/plugin/select.cpp", language="none", description="VTP14 N1 rank-aware selection", edits=(
    _edit(
        "n1-scan-decl",
        "                           const Registry::RowFilter* accept, std::string_view only,\n"
        "                           SelectionTrace& t, std::vector<std::string>* misses);",
        "                           const Registry::RowFilter* accept, std::string_view only,\n"
        "                           SelectionTrace& t, std::vector<std::string>* misses,\n"
        "                           uint32_t need = 0); /* BC_VTP14_N1_SCAN_DECL */",
        guard="BC_VTP14_N1_SCAN_DECL",
    ),
    _edit(
        "n1-select-impl",
        "const KernelRow* Registry::select(std::string_view op, const Geometry& g, int domain,\n"
        "                                  SelectionTrace* why, bool record, const RowFilter* accept) {",
        "const KernelRow* Registry::select(std::string_view op, const Geometry& g, int domain,\n"
        "                                  SelectionTrace* why, bool record, const RowFilter* accept,\n"
        "                                  int rank) { /* BC_VTP14_N1_SELECT_IMPL */",
        guard="BC_VTP14_N1_SELECT_IMPL",
    ),
    _edit(
        "n1-select-scan",
        "    const KernelRow* best = scan_rows(*this, rows, g, domain, device_facts_, derived_keys, accept,\n"
        "                                      {}, t, &misses);",
        "    const KernelRow* best = scan_rows(*this, rows, g, domain, device_facts_, derived_keys, accept,\n"
        "                                      {}, t, &misses, rank_bits(rank)); /* BC_VTP14_N1_SELECT_SCAN */",
        guard="BC_VTP14_N1_SELECT_SCAN",
    ),
    _edit(
        "n1-select-in-scan",
        "    const KernelRow* best = scan_rows(*this, rows_for(op), g, domain, device_facts_, derived_keys,\n"
        "                                      accept, plugin, t, &misses);",
        "    const KernelRow* best = scan_rows(*this, rows_for(op), g, domain, device_facts_, derived_keys,\n"
        "                                      accept, plugin, t, &misses,\n"
        "                                      rank_bits(-1)); /* BC_VTP14_N1_SELECT_IN_SCAN */",
        guard="BC_VTP14_N1_SELECT_IN_SCAN",
    ),
    _edit(
        "n1-scan-def",
        "                           const Registry::RowFilter* accept, std::string_view only,\n"
        "                           SelectionTrace& t, std::vector<std::string>* misses) {",
        "                           const Registry::RowFilter* accept, std::string_view only,\n"
        "                           SelectionTrace& t, std::vector<std::string>* misses,\n"
        "                           uint32_t need) { /* BC_VTP14_N1_SCAN_DEF */",
        guard="BC_VTP14_N1_SCAN_DEF",
    ),
    _edit(
        "n1-scan-guard",
        "        std::string whynot;\n"
        "        bool ok = row_matches(*r, g, facts, derived_keys, &whynot);",
        "        /* BC_VTP14_N1_SCAN_GUARD: a device row whose code the asking rank's card (or, for a question\n"
        "         * asked for no rank, every rank's card) does not run is refused by name, and the next\n"
        "         * library answers. Host rows carry every bit. */\n"
        "        if (need && (reg.row_rank_mask(*r) & need) != need) {\n"
        "            const std::string whynot =\n"
        "                (need & (need - 1u)) == 0u\n"
        "                    ? fmt(\"plugin '%s' has no device code for rank %d's card\", r->plugin.c_str(),\n"
        "                          __builtin_ctz(need))\n"
        "                    : fmt(\"plugin '%s' has no device code for every rank's card\", r->plugin.c_str());\n"
        "            t.candidates.push_back({ r->plugin, r->info->name, r->info->priority, false, whynot });\n"
        "            if (std::find(misses->begin(), misses->end(), whynot) == misses->end())\n"
        "                misses->push_back(whynot);\n"
        "            continue;\n"
        "        }\n"
        "        std::string whynot;\n"
        "        bool ok = row_matches(*r, g, facts, derived_keys, &whynot);",
        guard="BC_VTP14_N1_SCAN_GUARD",
    ),
    _edit(
        "n1-resolve-impl",
        "Resolved Registry::resolve(std::string_view op, const Geometry& g, int domain, SelectionTrace* why,\n"
        "                           const RowFilter* accept, bool record) {",
        "Resolved Registry::resolve(std::string_view op, const Geometry& g, int domain, SelectionTrace* why,\n"
        "                           const RowFilter* accept, bool record, int rank) { /* BC_VTP14_N1_RESOLVE_IMPL */",
        guard="BC_VTP14_N1_RESOLVE_IMPL",
    ),
    _edit(
        "n1-resolve-forward",
        "    r.row = select(op, g, domain, &t, false, accept);",
        "    r.row = select(op, g, domain, &t, false, accept, rank); /* BC_VTP14_N1_RESOLVE_FORWARD */",
        guard="BC_VTP14_N1_RESOLVE_FORWARD",
    ),
))

# ---------------------------------------------------------------- core/plugin/bands.cpp
BANDS = FilePatch(path="core/plugin/bands.cpp", language="none", description="VTP14 N1 rank through bands", edits=(
    _edit(
        "n1-bands-impl",
        "std::vector<Band> Registry::build_bands(std::string_view op, std::string_view ranged_key,\n"
        "                                        int64_t lo, int64_t hi, const Geometry& base,\n"
        "                                        const RowFilter* accept) {",
        "std::vector<Band> Registry::build_bands(std::string_view op, std::string_view ranged_key,\n"
        "                                        int64_t lo, int64_t hi, const Geometry& base,\n"
        "                                        const RowFilter* accept, int rank) { /* BC_VTP14_N1_BANDS_IMPL */",
        guard="BC_VTP14_N1_BANDS_IMPL",
    ),
    _edit(
        "n1-bands-forward",
        "                b.dom[dom] = resolve(op, g, dom, &t, accept, record);",
        "                b.dom[dom] = resolve(op, g, dom, &t, accept, record, rank); /* BC_VTP14_N1_BANDS_FORWARD */",
        guard="BC_VTP14_N1_BANDS_FORWARD",
    ),
))

# ---------------------------------------------------------------- core/build
BUILD_H = FilePatch(path="core/build/rad_build.h", language="none", description="VTP14 N1 builder rank", edits=(
    _edit(
        "n1-builder-rank",
        "    Registry& reg_;\n"
        "    Program prog_;",
        "    Registry& reg_;\n"
        "    /* BC_VTP14_N1_BUILDER_RANK: this declare's rank, from RadBuildCtx; selection is asked for it. */\n"
        "    int rank_ = -1;\n"
        "    Program prog_;",
        guard="BC_VTP14_N1_BUILDER_RANK",
    ),
))

BUILDER = FilePatch(path="core/build/rad_builder.cpp", language="none", description="VTP14 N1 builder rank", edits=(
    _edit(
        "n1-builder-ctor",
        "Builder::Builder(Registry& reg, const RadModelMeta& meta, const RadBuildCtx& ctx)\n"
        "    : reg_(reg) {",
        "Builder::Builder(Registry& reg, const RadModelMeta& meta, const RadBuildCtx& ctx)\n"
        "    : reg_(reg), rank_(ctx.rank) { /* BC_VTP14_N1_BUILDER_CTOR */",
        guard="BC_VTP14_N1_BUILDER_CTOR",
    ),
    _edit(
        "n1-builder-bands",
        "    oi.bands = reg_.build_bands(oi.op, oi.ranged_key, oi.range_lo, oi.range_hi, oi.base,\n"
        "                                oi.weights.empty() ? nullptr : &accept);",
        "    oi.bands = reg_.build_bands(oi.op, oi.ranged_key, oi.range_lo, oi.range_hi, oi.base,\n"
        "                                oi.weights.empty() ? nullptr : &accept,\n"
        "                                rank_); /* BC_VTP14_N1_BUILDER_BANDS */",
        guard="BC_VTP14_N1_BUILDER_BANDS",
    ),
))

# ---------------------------------------------------------------- core/config.cpp
# v2.5.0 rewrote the CLI as a declarative option table (config_opts()'s kOpts): one ConfigOpt per flag
# carrying its help, parse lambda and show lambda, so the old help/parse/explain edits are now two table
# entries, before the --p2p entry as the old rows sat before the --p2p row. The old n1-config-explain's
# show logic lives in the entries' show lambdas (no separate edit remains for it).
CONFIG = FilePatch(path="core/config.cpp", language="none", description="VTP14 N1 --rank-devices", edits=(
    _edit(
        "n1-config-options",
        "        opt_custom(\"--p2p\", \"MODE\",\n",
        "        opt_custom(\"--rank-devices\", \"BDFS\",\n"
        "                \"BigCherry VTP14: rank i on the i-th card, by PCI address\\n\"\n"
        "                \"(0000:03:00.0,...), exactly --tp of them; the only way to serve\\n\"\n"
        "                \"on cards of different architectures\",\n"
        "                [](const char*, const char* v, Config* c, ParseCtx*) {\n"
        "                    std::string why;\n"
        "                    if (!bc_parse_bdf_list(v, &c->rank_devices, &why)) {\n"
        "                        RAD_ERR(\"--rank-devices: %s\", why.c_str());\n"
        "                        return false;\n"
        "                    }\n"
        "                    return true;\n"
        "                },\n"
        "                [](const Config& c) { /* BC_VTP14_N1_HELP */\n"
        "                    return joined_vec(c.rank_devices, \"radiance's own choice, one architecture\"); }),\n"
        "        opt_flag(\"--tp-wire-unvalidated\",\n"
        "                 \"BigCherry VTP14, lab only: allow the lossy --tp-wire across\\n\"\n"
        "                 \"--rank-devices ranks it is not validated on (fault diagnosis)\",\n"
        "                 &Config::tp_wire_unvalidated, true,\n"
        "                 [](const Config& c) { /* BC_VTP14_N1_PARSE */\n"
        "                     return std::string(c.tp_wire_unvalidated ? \"on (lab diagnosis)\" : \"off\"); }),\n"
        "        opt_custom(\"--p2p\", \"MODE\",\n",
        guard="BC_VTP14_N1_HELP",
        max_span=2,
    ),
    _edit(
        "n1-config-include",
        "#include \"place/planner.h\"\n",
        "#include \"place/planner.h\"\n"
        "#include \"plugin/bc_rank_devices.h\" /* BC_VTP14_N1_CONFIG_INCLUDE */\n",
        guard="BC_VTP14_N1_CONFIG_INCLUDE",
        max_span=2,
    ),
))

# ---------------------------------------------------------------- core/engine_bringup.cpp
ENGINE = FilePatch(path="core/engine_bringup.cpp", language="none", description="VTP14 N1 engine start", edits=(
    _edit(
        "n1-engine-dump-every-rank",
        "    Program& p = ranks_[0]->program;\n    fputs(dump_graph_str(p, nullptr).c_str(), stdout);\n",
        "    /* BC_VTP14_N1_DUMP_RANKS: --debug-graph lists every rank; upstream prints rank 0 only. */\n"
        "    for (auto& r : ranks_) fputs(dump_graph_str(r->program, nullptr).c_str(), stdout);\n",
        guard="BC_VTP14_N1_DUMP_RANKS",
        max_span=3,
    ),
    _edit(
        "n1-engine-include",
        "#include \"build/startup.h\"\n",
        "#include \"build/startup.h\"\n"
        "#include \"plugin/bc_rank_devices.h\" /* BC_VTP14_N1_ENGINE_INCLUDE */\n"
        "#include \"plugin/bc_rank_engine.h\"\n",
        guard="BC_VTP14_N1_ENGINE_INCLUDE",
        max_span=2,
    ),
    _edit(
        "n1-engine-devices",
        "    if (s < 0) { RAD_ERR(\"no usable device\"); return s; }\n",
        "    if (s < 0) { RAD_ERR(\"no usable device\"); return s; }\n"
        "    /* BC_VTP14_N1_ENGINE_DEVICES: an explicit ordered list replaces the one-architecture choice,\n"
        "     * before anything is read or loaded. The admission is bc_rank_devices_admit. */\n"
        "    if (!cfg_.rank_devices.empty()) {\n"
        "        BcRankDevicesAdmission admitted;\n"
        "        RAD_TRY(bc_admit_rank_devices(cfg_, &admitted));\n"
        "        devs = admitted.ordinals;\n"
        "        decide(\"--rank-devices\", admitted.ranks, admitted.decision);\n"
        "    }\n",
        guard="BC_VTP14_N1_ENGINE_DEVICES",
    ),
    _edit(
        "n1-engine-native-code-device",
        '        reg_->set_code_devices(std::vector<int>(devs.begin(), devs.begin() + (ptrdiff_t)n_ranks));',
        '        if (cfg_.rank_devices.empty()) { /* BC_VTP14_N1_NATIVE_CODE_DEVICE */\n'
        '            reg_->set_code_devices(std::vector<int>(devs.begin(), devs.begin() + (ptrdiff_t)n_ranks));\n'
        '        } else {\n'
        '            const std::vector<int> rank_devs(devs.begin(), devs.begin() + cfg_.tp);\n'
        '            RAD_TRY(reg_->set_rank_code_devices(rank_devs));\n'
        '        }',
        guard="BC_VTP14_N1_NATIVE_CODE_DEVICE",
        max_span=6,
    ),
    _edit(
        "n1-engine-gate",
        "    RAD_TRY(rad_gate_reference_kernels(ranks_[0]->program, cfg_.accept_reference_kernels, \"serve\"));\n",
        "    if (cfg_.rank_devices.empty()) {\n"
        "        RAD_TRY(rad_gate_reference_kernels(ranks_[0]->program, cfg_.accept_reference_kernels, \"serve\"));\n"
        "    } else { /* BC_VTP14_N1_ENGINE_GATE */\n"
        "        /* Ranks of different cards select different rows, so every rank's program is checked:\n"
        "         * reference kernels, the collectives every rank issues, and a receipt of what each runs. */\n"
        "        std::vector<std::vector<BcCollStep>> colls(ranks_.size());\n"
        "        for (const auto& rp : ranks_) {\n"
        "            const Rank& r = *rp;\n"
        "            LogRank lr(r.index);\n"
        "            RAD_TRY(rad_gate_reference_kernels(r.program, cfg_.accept_reference_kernels, \"serve\"));\n"
        "            colls[(size_t)r.index] = bc_report_rank_program(r.program, r.index, r.device);\n"
        "        }\n"
        "        std::string why;\n"
        "        if (bc_rank_collectives_agree(colls, &why) != RAD_OK) {\n"
        "            RAD_ERR(\"--rank-devices: the ranks' collectives differ: %s\", why.c_str());\n"
        "            return RAD_E_STATE;\n"
        "        }\n"
        "    }\n",
        guard="BC_VTP14_N1_ENGINE_GATE",
    ),
))

# ---------------------------------------------------------------- tests/config_test.cpp
CONFIG_TEST = FilePatch(path="tests/config_test.cpp", language="none", description="VTP14 N1 option inventory", edits=(
    _edit(
        "n1-config-test-value",
        "        { \"--max-source-pixels\", { \"1000000\" } },\n",
        "        { \"--max-source-pixels\", { \"1000000\" } },\n"
        "        { \"--rank-devices\", { \"0000:03:00.0,0000:07:00.0\", \"--tp\", \"2\" } }, /* BC_VTP14_N1_CONFIG_TEST */\n",
        guard="BC_VTP14_N1_CONFIG_TEST",
        max_span=2,
    ),
))

PATCHES = (
    RAD_CORE,
    REGISTRY_H,
    LOADER,
    SELECT,
    BANDS,
    BUILD_H,
    BUILDER,
    CONFIG,
    ENGINE,
    CONFIG_TEST,
    _created("core/plugin/bc_rank_devices.h", "bc_rank_devices.h", "BC_VTP14_N1: an explicit, ordered rank"),
    _created("core/plugin/bc_rank_devices.cpp", "bc_rank_devices.cpp", "BC_VTP14_N1: see bc_rank_devices.h"),
    _created("core/plugin/bc_rank_engine.h", "bc_rank_engine.h", "BC_VTP14_N1: the engine-side parts"),
    _created("core/plugin/bc_rank_engine.cpp", "bc_rank_engine.cpp", "BC_VTP14_N1: see bc_rank_engine.h"),
    _created("tests/bc_rank_devices_test.cpp", "bc_rank_devices_test.cpp", "BC_VTP14_N1 (BigCherry managed patch rad0016)"),
)
