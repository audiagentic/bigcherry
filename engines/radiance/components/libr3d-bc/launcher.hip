// Build the upstream kernel translation unit byte-for-byte unchanged.
// Stage 1 deliberately registers no override rows: stage 2 adds the narrow-K
// launcher and a constrained row, without altering this included implementation.
#include <r3dh_gemm_i8a8.hip>
