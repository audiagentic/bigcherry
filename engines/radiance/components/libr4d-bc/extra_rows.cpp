// libr4d-bc adds no row beside the shared one (registry.cpp); libr2d-bc's extra_rows.cpp adds its MoE rows.
#include "rad_abi.h"

int bc_extra_row_count() { return 0; }
const RadKernelInfo* bc_extra_row_at(int) { return nullptr; }
int bc_extra_row_concurrent(int) { return 0; }
int bc_extra_row_chain(int) { return 0; }
int bc_extra_op_count() { return 0; }
const char* bc_extra_op_at(int) { return nullptr; }
