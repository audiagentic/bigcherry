# H13 common fixture/output bridge: bounded missing-contract result

The bridge is **not ready**. The supplied native RKB reader cannot consume the
frozen H04/H13a operands, and replay cannot export its complete checked output.
This is the brief's source-backed fallback, not an implemented RKB adapter.
The offline audit/proof is reviewable separately from bridge integration and
hardware qualification. No source/pin selection, provider build, device access,
or production change was performed. PR #2143 subsequently merged, making
[H13a](../H13a/README.md) available on main. Native owner patch approval and
source selection remain open.

Native citations below are relative to the supplied Radiance source snapshot;
[source-digests.json](source-digests.json) identifies every cited native file.
They do not attest an installed or ABI-matched provider. Negative findings are
bounded to these supplied files and the inspected CLI, not all native sources
or future versions. Repository citations
refer to unchanged files. PR2143 was OPEN at inspection: its H13a writer/oracle
and format document were read-only references, not copied or integrated.
KAB04 is the bridge audit. [KAB02](../KAB02/README.md) records pilot
preparation, and [KAB03](../../planning/completed/run-kernel-ab/KAB03.md) owns
the legacy H13a implementation.

## Actual native contract and the blocking seams

| Boundary | Direct source | Consequence |
| --- | --- | --- |
| File identity | `tools/kfixture.cpp:20,130-190,192-211`; `tools/kfixture.h:43-46` | Magic `RKB1`, current version6; versions4/5/6 load. This is not the worker v3 capture or H13a operand file. |
| Serialized fields | `tools/kfixture.cpp:130-190,192-309`; `tools/kfixture.h:69-118` | Case op/seed/m/band, typed parameters, operand role/dtype/shape/draw laws/encoding/selection, and reference summaries. No raw input planes, runtime expert map or paired canonical BF16 payload. |
| Drawn inputs | `tools/kfixture.h:20`; `tools/rad_kbench.cpp:1321-1385`; `tools/kfixture.cpp:510-614` | Replay draws activations, sorted tokens and offsets from seeds/laws, rather than importing H04 routes or paired converted activations. A matching seed string is not byte identity. |
| Drawn weights | `tools/kfixture.cpp:675-724,790-860`; `tools/rad_kbench.cpp:1371-1378,1451-1465` | Expert entry planes derive from weight identity, entry and selected plane; even layout redraws those planes. Changing only draw_case would leave layout using different weights. |
| Fixed table/second scale | `libhalo/halo_layout.cpp:1052-1059,1164-1181`; `libhalo/halo_args.h:279-300`; `tools/kfixture.cpp:826-841` | Native relayout requires exactly kW4nlTable and F32 2^-13. The generic floating-plane draw does not establish those fixed bytes; no successful native one-cell replay is inferred. |
| Checked output | `tools/rad_kbench.cpp:1652-1665,1696-1710`; `tools/kfixture.h:9-18,99-105` | Device output is read into own[k], widened internally and reduced to norm/count/1024 samples/32 projections. No full BF16 output export to the independent oracle. A summary cannot recover 12,800 checked values. |
| Timing identity | `tools/rad_kbench.cpp:1790-1808`; `tools/kbench_core.cpp:605-626` | The timing operand variant can replace expert offsets with skewed counts. Frozen checked routes are not automatically frozen timed routes. |
| CLI | `tools/rad_kbench.cpp:2221-2336,2399-2476` | record/rerecord/record-rows and fixture replay exist. No canonical operand import, BF16 pairing or raw checked-output export option exists here. No proposed option in this document is a working command. |

A native-to-canonical seeded export could provide a different common synthetic
cohort, but it would not preserve this already frozen canonical BF16/scale/code
cohort. It would still need paired BF16 conversions, runtime maps, exact fixed
table/scales and full checked output. Renaming a capture `.rkb`, replacing report
names/dtypes, or inserting independent oracle summaries into an unrelated seeded
RKB would falsely assert common inputs.

## Exact one-cell mapping to preserve

The boundary is gate/up at M1/E512/TK10/N1280/K2560, parts2, a_order=token,
group128/a_group128, with ten complete sorted output rows. E512 is a synthetic
isolated-op declaration, not evidence of production rank ownership.

The H04 worker capture has header `<9I>`, 512 little-endian i32 runtime slots,
ten routes `<iiHH>`, 2560 E4M3 codes and twenty F32 scales: 4844 bytes at this
geometry. `worker_harness.h:11-15,17-40,88-109` in the repository defines this
capture and deliberately omits BF16. H04's public decode/validate functions own
its structural and semantic checks. V3 alone cannot reconstruct the source
BF16 or model weights.

The read-only H13a v1 operand interface adds the exact 2560-u16 canonical BF16
plane and ten N-by-K logical W4 code matrices plus N-by-(K/64) E4M3 scales,
in ascending routed **runtime slot** order (33,289,992 total bytes). The route
list preserves model expert, BF16 route weight and token/top-k slot. Map model
expert through capture.slots **before** sorting or choosing parity. Preserve
absent experts and refuse a routed absent/duplicate runtime expert for this
fixed-cell interface. `engines/radiance/components/moe-remote/moe_lane_front.h:155-172`
and `moe_lane_gemm.h:386-416` define runtime mapping and token gathering.

Native operand numbering is source-backed by `libref/ref_shapes.cpp:2731-2774`
and `libhalo/halo_layout.cpp:232-259`: a0 `[1,2560]`, a_scale1 `[1,20]`, even
weight/scale tables2/3, sorted_tok4 `[10]`, expert_offset5 `[513]`, odd
tables6/7, y8 `[10,1280]`, optional split9. Each class has 256 entries; runtime
expert e selects class e%2, entry e/2. The desired native and legacy maps must
share cumulative counts off[e+1] and stable sorted token*10+slot values, with
end offset10 and exact coverage, not inferred expert IDs from row numbers.
`libref/ref_registry.cpp:2194-2226` and `libref/ref_moe.cpp:466-575` state these
semantics and `a_order` explicitly. Route weights are retained but not multiplied
at the gate/up row boundary; reduction is outside this cell.

For this dtype, the provider's scale operand **after layout** has 40 bytes per
row. Do not replace the source-declared/reference encoding descriptor with that
physical shape or pretend the generic ref shape alone describes the packed
plane. Use the selected encoding and the existing layout hooks. The fixture
currently has no import seam for the ten frozen entries plus an explicitly
specified policy for the remaining 502 class-table entries. Choosing zero,
random or sparse entries silently is not a supported bridge. Do not allocate a
full E512 dense logical table just to conceal this contract gap.

## Physical transforms and independently checked semantics

Canonical native U4 packs logical elements2j/2j+1 into the low/high nibble of
byte j. `libhalo/halo_layout.cpp:992-995,1069-1104` permutes each eight-code group
into four bytes, byte b = code[b] | code[b+4]<<4. The inverse applies the two
field swaps in reverse order. This **matches** the legacy lane's physical
nibble order for this cell; the interfaces and table addressing still differ.
Do not invent a difference or normalize names to assert sameness.
`moe_lane_gemm.h:432-445` independently indexes that legacy order.

The native hooks validate fwht128 encoding, U4 codes, F32 table, E4M3 per64
scales and second-level F32 scale (`halo_layout.cpp:997-1048`). Relayout checks
the exact 16-entry table and 2^-13, copies scale bytes unchanged, and permutes
codes; inverse restores canonical codes/table/second scale
(`:1154-1210`). Canonical scale/table **bytes** must remain frozen: a numerically
similar re-encoding or a separately seeded table is not accepted input identity.

Canonical BF16 must be retained before separate E4M3 and INT8 conversions.
`libhalo/halo_quant_act_fp8.hip:78-113` loads BF16 exactly, applies 128-wide
Hadamard, computes positive absmax/448 or absmax/127 (zero group scale1), then
clamps E4M3 to +-448 or INT8 to +-127 with nearest-even INT8 rounding. H13a's
independent reference uses recursive FP32 Sylvester stages and enumerated E4M3
nearest values rather than the writer's bit-packer. The logical product is
level[code] * E4M3(weight_scale) * 2^-13 * quantized_activation * act_scale;
BF16 output rounding and accumulation envelope are checked separately. Native
INT8 and legacy E4M3 references differ; neither reference qualifies the other's
device output. Production lane rules are `moe_lane_gemm.h:13-34,408-456`;
native table/scaling rules are `halo_args.h:273-300` and
`halo_rows.cpp:10157-10169`.

[offline-layout-proof.json](offline-layout-proof.json) records a seed17 synthetic
real-geometry proof. An ignored host probe compiled only the actual supplied
moew4_bytes/moew4_nibbles/moew4_permute functions, then checked all ten matrices
against independently indexed lane bytes and exact canonical inverse. All
32,768,000 logical codes round-trip; scale bytes and canonical BF16 are hashed.
Six **executed** native function mutants fail: omit byte shuffle, omit nibble
shuffle, reverse forward order, reverse inverse order, corrupt byte mask,
corrupt nibble mask. Inverse-order mutation retains correct forward bytes but
fails the inverse, demonstrating the separate inverse gate matters.

The read-only H13a suite additionally checks every one of 12,800 synthetic
BF16 elements for each reference kind; source mutants cover INT8 range/RNE,
E4M3 exponent bias, BF16 RNE, Hadamard sign, weight sign and scale factor.
Wrong output row order, truncation, unwritten sentinels, wrong header/coverage,
activation/conversion bytes, W4 codes and nonidentity runtime-slot mapping are
exercised. These are observed host behaviour checks, **not** native RKB input
identity, full provider hook execution, actual conversion parity, device output,
performance or serving evidence. No native fixture or native raw output is
produced by this result.

## Minimal existing-owner change to unblock (proposed, not implemented)

Keep the change in native tools/kfixture and Replay, with H04 decoding and
H13a canonical/oracle ownership retained. Do not add an executor or pipeline.
The smallest required owner patch has four connected seams:

1. Add a versioned, bounded exact-byte operand/selected-plane payload to the
   native fixture owner (or one explicitly bound companion owned by it).
   Its writer and reader must mirror each other and reject unsupported versions,
   overflow, missing/extra payloads, wrong shapes, short/trailing data and bad
   digests before allocation. Existing v4-v6 seeded cases remain honestly seeded;
   they cannot be relabelled as exact imported cases. Bind original H04 bytes,
   model-to-runtime map, canonical BF16, both conversion planes and all frozen
   per-entry codes/table/scales by SHA256; specify all E512 table entries or an
   owner-supported sparse materialization policy explicitly.
2. Have Replay::draw_case obtain imported logical inputs and selected planes
   from that same validated payload. Replace the redraw callback in
   Replay::lay_out_table with those identical per-entry planes; use
   kf_lay_table/kf_lay_weight and provider layout/relayout/unrelayout hooks,
   not an adapter's guessed physical tensor descriptor. Prove logical bytes
   restored through **both** provider and legacy physical transforms with a
   nonidentity runtime map; bind layout tag, dtype, declared/physical shape and
   hook/source identities. Refuse mismatched fixed tables/scale.1 rather than
   silently changing them to make the native loader accept.
3. Export exactly the completed checked y8 BF16 bytes after synchronization and
   guard validation, before widening/digesting/releasing buffers. Use a fresh
   nonaliasing output, no overwrite; a failure/timeout/cache-only/timing-only
   path cannot emit a successful raw-output receipt. Bind case, actual row and
   provider, fixture/payload/source/ABI and output SHA256, dtype/shape/stride,
   sorted-row map, launch/readback/guard status and checked-versus-timed origin.
   Existing summary/cache records are insufficient for all-element checking.
   Feed that export to the independent **matching dtype** oracle unchanged.
4. For an exact imported case, pin all timed operands to the checked payload;
   disable the timing-input route substitution for that mode, or explicitly
   treat the changed timing cohort as incomparable. Emit proof that checked
   and timed input/route hashes agree, and preserve conversion-chain accounting
   at the common BF16 boundary before any paired timing qualification.

Before acceptance: one-cell native reader/writer roundtrip with frozen seed17
bytes; nonidentity map and both parity classes; exact scale/table preservation;
wrong transform/inverse/slot permutation/quantization/scale bytes refused; shape,
coverage, truncation and extra data refused; >5 executed behavioural mutants;
all-element independent output check and stale/cache/timing-only refusal. Obtain
independent owner review of the implementation against the merged H13a interface. This proposed
contract is intentionally not a new wire schema or advertised CLI: implementation
and integration review must select the bounded payload representation.

Lead gates remain: approved matched native source/build/ABI/provider, complete
common fixture/output contract and analyzer, actual conversion correctness,
checked native/legacy output and guards, full-chain timing, A/A calibration,
measured budget and a lead-scheduled one-card window. Hardware qualification,
performance comparison, source/pin choice and legacy retirement remain outside
this slice. See [KAB02](../KAB02/README.md) for the wider pilot blockers.

## Validation and disposition

Validation results are recorded in [validation.json](validation.json). Raw local
commands/logs, generated operand/output, extracted host test and compiler outputs
stay ignored under the task's existing artifacts owners. The independent required masked core/lab/docs run passed 1,157 tests and
403 subtests, with 12 skips and only the two known queue-3/40 native KLD
reference-arm baseline failures. No new lab files, including markdown, were
introduced, so no TOOL_DISPOSITION entry is needed. No production implementation
or sibling source was edited. Independent review RV9802 verifies the retained hashes and
reruns the actual host permutation mutants; its current results and historical
H13a snapshot distinction are in [finish-validation.json](finish-validation.json).

PR #2143 satisfied the H13a merge prerequisite for publishing this audit.
Publication remains subject to integration validation and the required checks.
Common bridge ready: **no**. Hardware qualified: **no**.
