"""Temporary Qwen4 checkpoint alias for the existing declaration path."""
import re
from bigcherry.patcher import Edit, FilePatch

BEFORE = '        if (out->arch == "ernie55moe") out->arch = "ernie55";\n'
AFTER = BEFORE + '''        // BC experimental bridge: retain original metadata; use existing Qwen4-Exp mapping.
        if (out->arch == "qwen4moe") {
            const char* text_type = gs("text_config.model_type");
            if (!text_type || std::strcmp(text_type, "qwen4_moe_text") != 0) {
                RAD_ERR("%s: unsupported Qwen4 wrapper for experimental bridge", path.c_str());
                return RAD_E_UNSUPPORTED;
            }
            out->arch = "qwen4exp";
        }
'''
PATCHES = (FilePatch(path="core/format/checkpoint.cpp", language="none",
    description="Experimental Qwen4 MoE wrapper mapping", edits=(Edit(
        id="qwen4-moe-checkpoint-alias", anchor=re.escape(BEFORE), mode="replace",
        text=AFTER, guard=re.escape('if (out->arch == "qwen4moe")'),
        expect_matches=1, max_span_lines=2,
        rationale="Reuse existing declaration and fail closed on unknown text wrapper"),)),)
