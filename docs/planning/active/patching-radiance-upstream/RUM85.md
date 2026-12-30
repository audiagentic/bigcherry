---
id: RUM85
order: 16
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-29T15:37:11.955926+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
priority: P1
work: M
---

# Compare ROCm 10.1 with 7.2.4 on Radiance 2.14.0

## Description

Moved unchanged from part C of [RUM79](../../completed/patching-radiance-upstream/RUM79.md), so that the finished 2.14.0 bump can close. The owner asked for this comparison on 29 December 2026 as part of the bump. It is still owed; nothing of it has started.

The question: is a build with ROCm 10.1 better or worse than the released one on ROCm 7.2.4? The answer is one recommendation with figures for each card type. Moving to 10.1 is not part of this item.

## Steps

1. [ ] **Build the repeatable compiler** (bigcherry-2, card-free). First point the host's "10.1" SDK entry at `<work-root>/toolchains/rocm-10.1.0/install`; until then it stays as it is. Upstream's recipe from its Dockerfile, without Docker: rebuild only `libLLVM` from ROCm's compiler source at the commit our copy names, with upstream's pairing patch. Put it in a shadow copy of the toolchain; the original stays as it is. Prove it as upstream does: with pairing off, the same bytes as the stock compiler; with pairing on, two builds of one unit give the same bytes.
2. [ ] **Compare the kernels card-free** (bigcherry-2): three builds of our libraries and upstream's, 7.2.4, 10.1 stock (pairing off) and 10.1 repeatable (pairing on). For each kernel that a production layout selects: registers, spills to slower memory, waves, code size. List what got worse first.
3. [ ] **Compare on cards** (bigcherry-4), see Validation. Then one recommendation to the owner: stay, or move. A move is its own pull request.

## Detailed Solution & Technical Design

**Toolchain.** The final 10.1.0 release is already unpacked under `<work-root>/toolchains/rocm-10.1.0`, beside the older 10.1.0rc2; both carry the same compiler commit. A small test program compiles with it for all three card types (checked 29 December 2026, nothing run). The host's entry for "10.1" still points at the rc2 copy; step 1 changes it. `/opt` is not touched.

**The pairing note.** LLVM 24 does not pair instructions the same way on each compile. A source build therefore turns pairing off, which upstream puts at 1.4–3.5 % on FP8 prefill tiles. Upstream's image uses a patched compiler instead. A fair comparison needs that patched compiler too, or 10.1 would lose for a reason upstream has removed. ROCm 7.2.4 (LLVM 22) has neither problem.

**Two changes at once.** 10.1 brings another compiler and another runtime. Kernel replay separates them: 7.2.4 kernels and 10.1 kernels under one runtime first, if it loads both, then the whole 10.1 build.

**The old side** is the released 2.14.0 build (bc-radiance 2140.0.0) and its stored gate results, all on 7.2.4.

## Code Samples & Guidance



## Files

The host's SDK entry, a shadow toolchain under the work root, and an evidence page. No engine file changes.

## Validation

The same 2.14.0 source built with 7.2.4 and with repeatable 10.1:

1. Kernel replay of the rows the production layouts select, on the XTX, the R9700 and the 6900 XT: output bytes and time. Kernels with other bytes are listed.
2. If the replay shows no clear loss: the [comparison gate](../../completed/patching-radiance-upstream/RUM80.md) on the 10.1 build, against the stored 2.14.0 results, and KL where output bytes differ.
3. One hour of mixed requests on the four-card layout with no reset or stall, since the runtime changes as well.

If the replay already shows a loss that no compiler option removes, stop there and record it.

## Effort & Risk

M. ROCm 10.1 changes every kernel and the runtime together, which is why it is measured apart from the bump.

## Standards



## Acceptance Criteria

- ROCm 10.1 is compared with 7.2.4 using the repeatable compiler
- One recommendation with figures for each card type went to the owner
- Moving to it is not needed to close

## Notes



## Change Log

- 2026-12-29T15:37:11.955926+00:00 (created-by): Created by bigcherry-3
- 2026-12-29T15:37:47.314459+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:effort_risk, section:acceptance_criteria
