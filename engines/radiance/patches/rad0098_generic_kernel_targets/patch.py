"""libgeneric for the cards libr4d does not name.

RAD_GPU_TARGETS names libr4d's targets (gfx12), and every other kernel library of this engine is a BigCherry component built
for its own cards. Upstream's shared kernels (libgeneric) are needed on all of them, including the remote-MoE helper's card, so
their target list takes the extra architectures the build names in BC_GENERIC_EXTRA_TARGETS.
"""
from __future__ import annotations

from bigcherry.patcher import Edit, FilePatch

PATCHES = (
    FilePatch(
        path="libgeneric/CMakeLists.txt",
        description="Append the build's extra architectures to libgeneric's device targets.",
        language="none",
        edits=(Edit(
            id="generic-extra-targets",
            anchor=r'^rad_plugin_gpu_targets\(GEN_GPU_TARGETS "\^gfx"\)$',
            text="\nlist(APPEND GEN_GPU_TARGETS ${BC_GENERIC_EXTRA_TARGETS})\nlist(REMOVE_DUPLICATES GEN_GPU_TARGETS)",
            guard=r"BC_GENERIC_EXTRA_TARGETS",
            max_span_lines=1,
            expect_matches=1,
            rationale="The one line that sets libgeneric's targets; the extra ones are appended right after it.",
        ),),
    ),
)
