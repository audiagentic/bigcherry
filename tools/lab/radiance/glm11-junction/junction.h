#pragma once
#include "rad_abi.h"

// Lab ABI. Pitches are in elements, independently for each matrix.
struct Junction {
    const uint16_t *x;
    uint16_t *residual, *out;
    const void *post_weight, *weight;
    int8_t *codes;
    float *scales;
    unsigned rows, n, x_ld, r_ld, out_ld, q_ld, s_ld;
    float post_eps, eps, wadd;
    bool fp32;
};
using Launch = int (*)(const Junction *, RadStream, bool);
