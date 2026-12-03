// libr2's W4NL64 prefill rows: the host-only launch contract (W4 prefill design, Slice 1).
//
// Pure parameter validation, the explicit moe_gemm_q schema positions, overflow checks, the GU
// part mapping and the band decisions. No device code and no row registration in this slice:
// later slices add the kernels and register rows against this contract, which they must pass.
//
// Where the numbers come from (the contract text, W4 prefill design section 3):
//   - the admission envelope ("Eligibility and bands"): dtype w4nl64a8h, group 128,
//     1 <= M <= 4096, 1 <= n_expert <= 512, 1 <= top_k <= 16, a_order token|sorted, explicit
//     parts / N_odd / K_odd, N and N_odd positive and divisible by 256, K and K_odd positive
//     and divisible by 128;
//   - the four rows and their M bands (the table at "Eligibility and bands"):
//     GU a_order=token parts=2, OutputLane 1-309 / Quad16 310-4096;
//     DN a_order=sorted parts=1, OutputLane 1-922 / Quad16 923-4096;
//   - the live tensor bounds ("Live tensor bounds and output semantics"), which validate()
//     checks, mirroring the native moe_gemm_q launcher's host preflight (libr4d/r4d_moe.hip,
//     moe_gemm_launch).
// The band crossovers are not transcribed: they are the RAD46 measured crossovers themselves,
// interpolated from the production latencies in moe-remote/rad46_rows_policy.h. The test pins
// them to the values the design states (309 and 922) so a moved measurement is a loud event.
#pragma once

#include "rad_abi.h"  // RadParam, RadArgs, RadTensor, the RAD_* status codes
// The measured RAD46 crossovers (host-only constexpr, no GPU).
#include "../moe-remote/rad46_rows_policy.h"

namespace r2_w4 {

// The admission envelope.
constexpr int kGroup = 128;    // "group = 128"
constexpr int kMaxM = 4096;    // "1 <= M <= 4096"
constexpr int kMaxExpert = 512;  // "1 <= n_expert <= 512"
constexpr int kMaxTopK = 16;   // "1 <= top_k <= 16"
constexpr int kNDiv = 256;     // "N,N_odd positive and divisible by 256"
constexpr int kKDiv = 128;     // "K,K_odd positive and divisible by 128"
constexpr int kGuParts = 2;    // the GU rows hold two stacked parts (fused gate/up)
constexpr int kDnParts = 1;    // the DN rows hold one

// The band edges, from the RAD46 measured crossovers (rad46_rows_policy.h:30-31).
constexpr int kGuCrossover = (int)r3_moe_gpu::kRad46GuCrossover;  // OutputLane through M=309
constexpr int kDnCrossover = (int)r3_moe_gpu::kRad46DnCrossover;  // OutputLane through M=922

enum class W4Class { Gu, Dn };  // GU: fused gate/up over token rows. DN: down over routed rows.
enum class W4Form { OutputLane, Quad16 };

struct Geometry {
    // The admitted parameters, checked. long long: the schema's parameters are long long, and the
    // narrowing checks below name where they stop fitting a 32-bit grid value.
    long long M, N, K, n_expert, top_k, group, a_group;
    long long N_odd, K_odd, parts;  // explicit: these rows take no op defaults for them
    const char* a_order;  // "token" (Gu) or "sorted" (Dn)
    const char* dtype;    // "w4nl64a8h"
    W4Class cls;
    // Derived, checked. T/Arows start nominal; validate replaces them with live bounds.
    long long Nmax, Kmax;      // the wider class
    long long Kmax_groups;     // Kmax / 128: the a_scale width
    long long T;               // nominal routed rows: M * top_k
    long long Arows;           // nominal activation rows: M (token) or T (routed)
    W4Form form;               // the band decision for M
    // Live operand extents, set by validate() only: the grids and stores use these, not the
    // band M.
    long long y_rows, y_pitch, a_rows, a_pitch, a_width, as_rows, as_width;
};

// The explicit schema positions. The rows take the existing moe_gemm_q unchanged
// (libr4d/r4d_rows.cpp, pMoeGemmQ and oMoeGemmQ); these tables are the rows' view of it: the
// same keys, order, roles and optionality. Admission separately requires explicit N_odd, K_odd
// and parts so missing odd-class geometry is rejected before selection. a_group stays
// optional: absent means 128, supplied values other than 128 fail preflight.
struct ParamSpec { const char* key; int type; int required; };
struct OperandSpec { const char* name; int role; int optional; };
int n_params();
const ParamSpec* param_at(int i);
int n_operands();
const OperandSpec* operand_at(int i);

// Parameter-only admission. Fills `out` (the live extents stay zero) and returns RAD_OK or a
// negative naming the refused rule: RAD_E_INVAL for a missing or mistyped required parameter,
// RAD_E_SCHEMA for a missing explicit N_odd / K_odd / parts, RAD_E_DTYPE for a dtype these rows
// do not admit (the INT8 form included), RAD_E_UNSUPPORTED for an unknown a_order or a
// non-128 a_group, RAD_E_SHAPE for an envelope violation.
int geometry(const RadParam* p, int n_p, Geometry* out);

// Structural host preflight: geometry, live extents, alignment and pitches. Encoding/layout
// qualification and device pointer-table readiness belong to later slices. A negative return
// is an error, never a fallback request. This pilot enqueues nothing.
// Returns RAD_OK or negative (RAD_E_INVAL / RAD_E_DTYPE / RAD_E_SHAPE / RAD_E_STRIDE /
// RAD_E_ALIGN as named in the checks below).
int validate(const RadArgs* a, Geometry* out);

// The band decision: OutputLane at and below the measured crossover, Quad16 above it
// (rad46_rows_policy.h, the production form rule: rows <= crossover).
W4Form form_for(W4Class cls, long long M);

// The GU part mapping: weight row p * (Nclass / parts) + j writes output column
// p * (Nmax / parts) + j; a narrower class fills the leading columns of each part and the rows
// after are zero (part_pad). `parts` is the row's (1 for DN, 2 for GU). Returns the value, or
// sets *ok to 0 on a range or overflow violation (a column that would not fit a 32-bit grid).
long long part_column(long long p, long long j, long long Nmax, long long Nclass, int parts, bool* ok);
long long part_pad(long long Nmax, long long Nclass, int parts, bool* ok);

}  // namespace r2_w4
