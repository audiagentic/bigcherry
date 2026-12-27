---
id: KSR07
order: 0
plan: tuning-kernel-specialisation
state: completed
created-at: '2026-12-22T21:15:14.347181+00:00'
breadth: ''
skill: ''
created-by: bigcherry-2
work: M
priority: P2
---

# Reusable kernel building blocks: measured patterns document and shared C++ templates

## Description

Each kernel we write repeats the same parts: cross-lane exchange, combining partial sums across waves, bf16 output rounding, launch padding, chaining, operand loading. The first own gfx11 kernel (GLM11) re-implements several that upstream also carries. Build up (1) a short document of measured patterns and (2) shared C++ templates for the parts, so a new kernel starts from parts already proven. Requested by the owner 2026-12-23.

## Steps

1. (Done, #3499) Document: docs/reference/engines/radiance/KERNEL_PATTERNS.md (measured facts only, each with its plan item).
2. Check which upstream helpers compile for gfx1100 with no shim header.
3. When the second native kernel exists: move the pieces both use; prove no change in instructions.
4. Streaming policy: only after GLM11's load-order measurement names a winner.

## Detailed Solution & Technical Design

Three layers, all compile-time (template arguments and if constexpr; no virtual call or function pointer in device code):

| Layer | Contents | Form |
|---|---|---|
| Pieces | lane exchange, K-split reduce, bf16 pair output, LDS barrier, launch padding | __device__ / host inline functions |
| Blocks | operand streaming (load order and look-ahead), scale fold, chain policy | template policy types |
| Shapes | K-parallel tile, output tile, decode | kernel templates over tile count, data type, policy |

Where: engines/radiance/components/kernel-shared/blocks/ (no library of its own; listed in engine.toml repo-inputs; tracked in the owning library's origins.toml), under KERNEL_LIBRARIES.md rules 2, 3 and 6.

Rules for a shared part:
- It states an operation, never another card's instruction. Each card has its own native body chosen at compile time; a card without one does not compile (no emulating fallback).
- An upstream header that compiles natively for the card is included, not rewritten (rule 3). Which of upstream's helpers qualify on gfx1100 without a shim header is the first thing to check.
- A part moves here when a second kernel uses it. No framework ahead of users.
- Only combinations a row can launch are instantiated (rule 8).

Order: document now; pieces with the second native kernel (h128 attention, GLM11); blocks only where a measurement shows one form wins; shapes last.

## Code Samples & Guidance

```
// kernel-shared/blocks/reduce.h: partial sums of KW waves (K split), added in ascending wave order (the order fixes the output bytes)
template <uint32_t KW, uint32_t NT, uint32_t SLOTS>
__device__ void reduce_in_wave_order(float (&out)[NT][SLOTS], LdsSlots& lds, uint32_t wave, uint32_t lane);

// a kernel is its shape plus policies
template <uint32_t NT, class Stream, class Chain>
__global__ void k_split_gemm(...) {
    Chain::wait();
    for (g = wave; g < groups; g += KW) { Stream::step<NT>(g, acc); fold(acc, scales, out); }
    reduce_in_wave_order<KW>(out, lds, wave, lane);
    Chain::done();
}
```

## Files

docs/reference/engines/radiance/KERNEL_PATTERNS.md; engines/radiance/components/kernel-shared/blocks/ (step 3); engine.toml repo-inputs; origins.toml.

## Validation

Smallest disproving test: move one piece (the K-split reduce) out of a native kernel into the header and compare the disassembly of every instantiation: identical instructions, identical resource records. Stop rule: if a piece cannot be shared with identical instructions, and no measurement shows the changed form is as fast and gives the same bytes, it stays in its kernel and the document records why.

## Effort & Risk



## Standards



## Acceptance Criteria

The document is merged; at least two kernels build from the shared pieces with no change in instructions, or the reason none can is recorded; no shim header, forced include or copy of upstream text is introduced.

## Notes

2026-12-27, closed. The pattern document is on main. A shared part needs two native kernels of our own that do the same work, and today there are none. The rule stays in [KSR05](../../active/tuning-kernel-specialisation/KSR05.md): when a second one exists, move the common part and prove that no instruction changes.

## Change Log

- 2026-12-22T21:15:14.347181+00:00 (created-by): Created by bigcherry-2
- 2026-12-22T21:15:40.695046+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:acceptance_criteria
- 2026-12-27T12:20:52.180204+00:00 (state-transition): State: pending → completed
