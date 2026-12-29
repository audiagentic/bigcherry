"""rad0020 (VTP14): the fp8 Qwen plugin's pipelined prefill as configuration (--pipelined-prefill, --pipelined-prefill-min-rows).

qwen35_fp8 already pipelines a wide prefill step (step_pipelined): the step's rows run as two pieces, and each block's
all-reduce for one piece runs on the second lane beside the other piece's work, bit for bit the serial step. Upstream
fixes both choices in the plugin: it pipelines at two ranks only, from 1024 rows (kPipeMinRows). Every all-reduce in
the pipelined step is the collective the serial step declares, at `overlap` 1, and selection picks its kernel by
world, size and peer access as for the serial one; nothing in the step depends on the rank count.

This patch makes both choices configuration, carried in the build context:

- `--pipelined-prefill auto|on|off`. `auto` (the default) is upstream's two ranks, and also three ranks under
  --tp-ownership (Geom::tp_owned), so the TP3 ownership prefills like the two-rank split it is compared with. `on`
  pipelines at any world of two or more ranks; `off` never pipelines.
- `--pipelined-prefill-min-rows N`: the narrowest step that pipelines; 0 (the default) is the plugin's own 1024.

Without either option the plugin behaves as upstream plus the three-rank ownership case.
Source-pinned to radiance v1.17.0 (19d4e8fe), applied after rad0019.
"""
from __future__ import annotations

import re

from bigcherry.patcher import Edit, FilePatch


def _edit(id: str, before: str, after: str, *, guard: str, max_span: int | None = None) -> Edit:
    return Edit(
        id=id,
        anchor=re.escape(before),
        mode="replace",
        text=after,
        guard=re.escape(guard),
        expect_matches=1,
        max_span_lines=max_span or max(2, before.count("\n") + 1),
        rationale="VTP14: pipelined prefill as configuration",
    )


ABI = FilePatch(path="abi/rad_builder.h", language="none", description="VTP14 pipelined prefill build context", edits=(
    _edit("pipe-ctx-fields", '} RadBuildCtx;',
            '\n'
            '    /* ---- BC_VTP14_PIPE_CTX (BigCherry rad0020) */\n'
            "    /* --pipelined-prefill: BC_PIPE_AUTO (0, the plugin's own rule), BC_PIPE_ON or BC_PIPE_OFF;\n"
            "     * --pipelined-prefill-min-rows: the narrowest pipelined step, 0 for the plugin's own.\n"
            '     * Trailing and zero-defaulted. */\n'
            '    int32_t pipelined_prefill;\n'
            '    int64_t pipelined_prefill_min_rows;\n'
            '} RadBuildCtx;\n'
            'enum { BC_PIPE_AUTO = 0, BC_PIPE_ON = 1, BC_PIPE_OFF = 2 };',
            guard='BC_VTP14_PIPE_CTX'),
))

ABI_LAYOUT = FilePatch(path="abi/rad_abi_layout_rows.h", language="none", description="VTP14 pipelined prefill ABI layout fingerprint", edits=(
    _edit(
        "pipe-layout-fields",
        "ABI_FIELD(RadBuildCtx, tp_ownership)\n",
        "ABI_FIELD(RadBuildCtx, tp_ownership)\n"
        "ABI_FIELD(RadBuildCtx, pipelined_prefill)\n"
        "ABI_FIELD(RadBuildCtx, pipelined_prefill_min_rows)\n",
        guard="ABI_FIELD(RadBuildCtx, pipelined_prefill_min_rows)\n",
    ),
))

RAD_CORE = FilePatch(path="core/rad_core.h", language="none", description="VTP14 pipelined prefill config", edits=(
    _edit(
        "pipe-config",
        "    std::string tp_ownership;\n",
        "    std::string tp_ownership;\n"
        "    /* BC_VTP14_PIPE_CONFIG: --pipelined-prefill auto|on|off (0|1|2) and its narrowest step, 0 the\n"
        "     * plugin's own. */\n"
        "    int     pipelined_prefill = 0;\n"
        "    int64_t pipelined_prefill_min_rows = 0;\n",
        guard="BC_VTP14_PIPE_CONFIG",
    ),
))

# v2.5.0 rewrote the CLI as a declarative option table (config_opts()'s kOpts): one ConfigOpt per flag
# carrying its help, parse lambda and show lambda. The old edits anchored on rad0018's inserted
# --tp-ownership config text (a cascade); in the table each flag is an independent entry, so the two
# options are two entries of their own, before the --p2p entry as the old rows sat. The old
# pipe-explain's show logic lives in the entries' show lambdas (no separate edit remains for it).
CONFIG = FilePatch(path="core/config.cpp", language="none", description="VTP14 --pipelined-prefill", edits=(
    _edit(
        "pipe-options",
        "        opt_custom(\"--p2p\", \"MODE\",\n",
        "        opt_custom(\"--pipelined-prefill\", \"MODE\",\n"
        "                \"BigCherry VTP14: pipeline a wide one-sequence prefill step\\n\"\n"
        "                \"(all-reduces on the second lane): auto (default: the plugin's own\\n\"\n"
        "                \"rule), on (any world of 2 or more), off\",\n"
        "                [](const char*, const char* v, Config* c, ParseCtx*) {\n"
        "                    if      (!std::strcmp(v, \"auto\")) c->pipelined_prefill = 0;\n"
        "                    else if (!std::strcmp(v, \"on\"))   c->pipelined_prefill = 1;\n"
        "                    else if (!std::strcmp(v, \"off\"))  c->pipelined_prefill = 2;\n"
        "                    else { RAD_ERR(\"--pipelined-prefill takes auto, on or off, not '%s'\", v); return false; }\n"
        "                    return true;\n"
        "                },\n"
        "                [](const Config& c) { /* BC_VTP14_PIPE_HELP */\n"
        "                    return std::string(c.pipelined_prefill == 1 ? \"on\" : c.pipelined_prefill == 2 ? \"off\" : \"auto\"); }),\n"
        "        opt_custom(\"--pipelined-prefill-min-rows\", \"N\",\n"
        "                \"BigCherry VTP14: the narrowest pipelined prefill step, at least\\n\"\n"
        "                \"128 rows; 0 (default) is the plugin's own\",\n"
        "                [](const char* f, const char* v, Config* c, ParseCtx*) {\n"
        "                    int64_t n = 0;\n"
        "                    if (!parse_int(f, v, 0, INT64_MAX, &n)) return false;\n"
        "                    /* Both pieces of a pipelined step are whole 64-row bands (pipe_rows), so at least 128. */\n"
        "                    if (n != 0 && n < 128) {\n"
        "                        RAD_ERR(\"--pipelined-prefill-min-rows: %lld is below 128 (0 is the plugin's own)\", (long long)n);\n"
        "                        return false;\n"
        "                    }\n"
        "                    c->pipelined_prefill_min_rows = n;\n"
        "                    return true;\n"
        "                },\n"
        "                [](const Config& c) { /* BC_VTP14_PIPE_PARSE */\n"
        "                    return c.pipelined_prefill_min_rows ? num_s(c.pipelined_prefill_min_rows)\n"
        "                                                       : std::string(\"the plugin's own\"); }),\n"
        "        opt_custom(\"--p2p\", \"MODE\",\n",
        guard="BC_VTP14_PIPE_HELP",
        max_span=2,
    ),
))

CONFIG_TEST = FilePatch(path="tests/config_test.cpp", language="none", description="VTP14 option inventory", edits=(
    Edit(id="rad0020-options",
         anchor=re.escape("const std::map<std::string, std::vector<std::string>> v = {\n"),
         mode="insert_after", text='#include "bc_rad0020_options.inc"\n', guard=re.escape('#include "bc_rad0020_options.inc"'),
         expect_matches=1, max_span_lines=2,
         rationale="our option values come first in the table, from our own file"),
))

ENGINE = FilePatch(path="core/engine_bringup.cpp", language="none", description="VTP14 pipelined prefill build context", edits=(
    _edit(
        "pipe-build-ctx",
        "    bc.tp_ownership = cfg_.tp_ownership.empty() ? nullptr : cfg_.tp_ownership.c_str();\n",
        "    bc.tp_ownership = cfg_.tp_ownership.empty() ? nullptr : cfg_.tp_ownership.c_str();\n"
        "    /* BC_VTP14_PIPE_BUILD_CTX */\n"
        "    bc.pipelined_prefill = cfg_.pipelined_prefill;\n"
        "    bc.pipelined_prefill_min_rows = cfg_.pipelined_prefill_min_rows;\n",
        guard="BC_VTP14_PIPE_BUILD_CTX",
    ),
))

QWEN = FilePatch(path="arch/qwen35_fp8/qwen35_fp8.cpp", language="none", description="VTP14 pipelined prefill mode", edits=(
    _edit(
        "pipe-model-field",
        "    bool      pipe_on = false;\n",
        "    bool      pipe_on = false;\n"
        "    int64_t   pipe_min_rows = 0;   /* BC_VTP14_PIPE_FIELD: the narrowest pipelined step (rad0020) */\n",
        guard="BC_VTP14_PIPE_FIELD",
    ),
    _edit(
        "pipe-mode",
        "    m.pipe_on = g.world == 2 && g.max_tok >= kPipeMinRows && !m.b_proj_on &&\n"
        "                m.relay_layer < 0;\n",
        "    /* BC_VTP14_PIPE_MODE (rad0020): --pipelined-prefill. auto is upstream's two ranks, and also\n"
        "     * three ranks under --tp-ownership; on is any world of two or more; off never. The narrowest\n"
        "     * step is --pipelined-prefill-min-rows, or kPipeMinRows. */\n"
        "    m.pipe_min_rows = ctx->pipelined_prefill_min_rows > 0 ? ctx->pipelined_prefill_min_rows : kPipeMinRows;\n"
        "    const bool pipe_want = ctx->pipelined_prefill == BC_PIPE_OFF ? false\n"
        "                         : ctx->pipelined_prefill == BC_PIPE_ON ? g.world >= 2\n"
        "                         : (g.world == 2 || (g.world == 3 && g.tp_owned));\n"
        "    m.pipe_on = pipe_want && g.max_tok >= m.pipe_min_rows && !m.b_proj_on &&\n"
        "                m.relay_layer < 0;\n",
        guard="BC_VTP14_PIPE_MODE",
    ),
    _edit(
        "pipe-ready-rows",
        "    if (!m.pipe_on || !m.b_pipe_cu || T < kPipeMinRows || T > m.g.max_tok ||\n",
        "    if (!m.pipe_on || !m.b_pipe_cu || T < m.pipe_min_rows || T > m.g.max_tok || /* BC_VTP14_PIPE_READY */\n",
        guard="BC_VTP14_PIPE_READY",
    ),
    _edit(
        "pipe-note-rows",
        "                    (long long)kPipeMinRows);\n",
        "                    (long long)m.pipe_min_rows); /* BC_VTP14_PIPE_NOTE_ROWS */\n",
        guard="BC_VTP14_PIPE_NOTE_ROWS",
    ),
))

_PIPE_GATE = "        m.pipe_on = m.span_on && g.world > 1 && ar_exact_write_rows(g) < g.max_tok;\n"
QWEN4 = FilePatch(
    path="arch/qwen4exp_fp8/qwen4exp_fp8.cpp", language="none",
    description="RSC55: report the existing span and fused-write decision for an explicit pipeline request",
    edits=(_edit(
        "pipe-report-decision", _PIPE_GATE, _PIPE_GATE + """
        if (ctx->pipelined_prefill == BC_PIPE_ON && g.rank == 0) {
            const char* state = m.pipe_on ? "ready" : g.world <= 1 ? "single"
                : ar_exact_write_rows(g) >= g.max_tok ? "fused" : "no-span";
            std::fprintf(stderr, "bc: pipelined-prefill requested: %s\\n", state);
        }
""", guard="bc: pipelined-prefill requested:"),),
)

OPTIONS = FilePatch(path="tests/bc_rad0020_options.inc", language="none", create=True, description="rad0020 option values", edits=(
    Edit(id="rad0020-options-file", anchor=r"\A", mode="insert_after", guard=re.escape("/* rad0020: our option values, included in the first line of config_test's legal_values table. */"), text=(
    "/* rad0020: our option values, included in the first line of config_test's legal_values table. */\n"
    '        { "--pipelined-prefill", { "on" } }, { "--pipelined-prefill-min-rows", { "2048" } }, /* BC_VTP14_PIPE_CONFIG_TEST */\n'
    )),
))

PATCHES = (ABI, ABI_LAYOUT, RAD_CORE, CONFIG, CONFIG_TEST, ENGINE, QWEN, QWEN4, OPTIONS)
