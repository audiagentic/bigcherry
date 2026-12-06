// Include the whole upstream unit as it stands in the tree.
#include <r4d_quant_act_fp8.hip>

// The static launcher inside that unit is the desired E4M3 Hadamard form.
// Kept private: the only public contract is the row table in registry.cpp.
extern "C" __attribute__((visibility("hidden")))
int r4d_quant_act_fp8_bc(const RadArgs* a, RadStream stream) {
    return rad_quant_act_fp8(a, stream, true);
}
