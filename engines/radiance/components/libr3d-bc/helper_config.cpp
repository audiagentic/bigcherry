// libr4d's BigCherry helper configuration (RCS29, the libr3 retirement): the two functions the moe helper (r3_moe_worker, worker_plugin_config.h) looks up in the card's own kernel
// library to install the helper settings (native / fp16 / ahalf MoE forms, the probe and refusal-trace switches) before any plugin callback runs. libr3 exports them because it
// compiles libr4d's whole row table, where r4d_rows.cpp defines them from libr4d's bc_helper_config.h; libr3d-bc does not build that table, so without this unit the helper
// cannot configure a libr3d-bc it is pointed at. The text is libr4d's header, unchanged (the same definition libr3.so carries: bc_r4d_configure_helper strong, bc_r4d_helper_config
// weak, as the header declares it). Exporting them only stores the settings: libr3d-bc's MoE units do NOT yet choose their execution form from them (libr3's rewrite of the
// grouped MoE unit does; that part is not built here, RCS29 S13 helper rows).
// tools/tests/release/test_helper_config_exports_in_libr3d_bc.py runs both functions in the built plugin.
#define BC_R4D_HELPER_CONFIG_IMPLEMENTATION
#pragma GCC visibility push(default)
#include "bc_helper_config.h"
#pragma GCC visibility pop
#undef BC_R4D_HELPER_CONFIG_IMPLEMENTATION
