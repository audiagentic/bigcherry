---
id: RUM79
order: 1
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-29T01:16:00.065720+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: L
priority: P1
---

# Bump Radiance to 2.14.0 (ABI 54), and make the next bump cheaper

## Description

Owner, 29 December 2026 (relayed by the lead): assess Radiance 2.14.0 and plan the bump as before, with each bump made easier than the last.

Move the pin from 2.13.0 (`fdf733d9307ee462d1ac270973b7b7c18fde8609`, ABI 53) to 2.14.0 (`9de96b5faed138c869a36611e8f269d229454c4c`, ABI 54). What changed, what it replaces of ours and the card-free trial are in the [assessment](../../../evidence/2026-12-29-rum79-radiance-2140/README.md).

**Decision proposed:** bump, after #4045 (RSC44) and #4048 have merged. The reasons are the launch-layer changes against whole-machine GPU stalls, cached prefixes that are no longer cut at admission, and the INT8 prefill change on the R9700. No speed gain is claimed; nothing was measured. This is about four times the size of the 2.13.0 change, and waiting makes the next step larger.

**Trial:** of 55 production patches 22 fit, 15 fail, 15 wait for one of those, 2 fail only on a test or help text, and 1 (rad0114) is now upstream. 2.13.0 needed three repairs.

The work is split so that the first part makes the port smaller and can be proven without a card.

## Steps

Owners are proposals; the lead assigns. The pin does not move before step 7. Upstream is read from `git.stilldeadco.de/radiance/radiance-ro`.

**Part A: make our patches hold, on the present pin (one pull request, card-free)**

1. [x] **Tidy the patches that break for no good reason** (bigcherry-4). Everything outside `tests/` in the composed source must come out byte for byte as before.
   - Our tests leave upstream's test files: rad0077, 0081, 0082, 0132 and 0147 go into our own included files, as RUM74 did for the cache tests. The stored graph digests that rad0027 and rad0028 rewrite are removed for the graphs we change, and our own test states the property that matters.
   - Fields added to `RadBuildCtx` and `RadArchProbe` (rad0018, 0020, 0048) are anchored on the closing line alone. The size checks add our fields to upstream's number instead of repeating the total.
   - Shorter anchors in rad0142 and rad0143.
2. [x] **`pin-triage --compose` goes on after the first failing patch** (bigcherry-5): it composes the patches that fit, runs the gates on them and lists the rest with a cause. Today it stops, and the 2.14.0 trial had to do this by hand. Add a gfx1030 gate.

**Part B: the bump (one pull request, on ROCm 7.2.4)**

3. [x] **Decide the cache: upstream's or ours** (codex-rum64-212, reviewed by bigcherry-3; card-free, can start now). Owner, 29 December: if ours is still better, we do not use upstream's at all. Decided on 29 December: ours. See below.
4. [x] **Port, card-free**, on a branch from main with part A.
   - Small ones (codex-eng22): rad0016 (new `record` parameter), 0002, 0027, 0056, 0098, 0121; then the 15 that waited for them. Drop rad0114, and the edit of rad0102 that upstream has. rad0044 and rad0055 only as far as the diagnostic sources need them.
   - Cache (codex-eng22), as decided below: rad0076, 0078 to 0083, 0132, 0142, 0143 and the `kv-cache` component.
   - Owned kernels (codex-eng22): `r4d_gemm_iqr` and `r4d_gemm_8a8_prefill.h`, from upstream's new text. `libexchange` gets the three park functions that the engine looks up. The engine asks only the first library that has them, so a layout with XTX and R9700 ranks would keep part of the memory; rad0150 asks every library.
5. [x] **Review of what applies but may mean something else** (bigcherry-3): admission against rad0036 and rad0133; the prefill staging choice against rad0136; the launch layer against rad0137 and rad0138; the new Glimmer attention rows against rad0056; memory locking against the host pool sums of rad0011. Approved the two-counter retry rule in rad0151 after three host scheduler cases. The ranking experiment now links against the owned cache.
6. [x] **Card-free gates**. [Results](../../../evidence/2026-12-29-rum79-radiance-2140/card-free.md). Compose every source and run all three syntax gates, component tests and `explain` for each shipped layout. Check the recorded bands in `layouts/radiance/graphs.json` and `fixtures/shipped_helper_selections.json` against the new libraries with the layout, own-row, HC and shadow tests. Try one host-only graph listing.
7. [x] **One `pin-bump v2.14.0` run**, after the only merge of main into the branch. Passed after resuming the same run. The old checkout remote failed, so the verified local fork supplied the tag to the checkout and the campaign mirror. The mandatory XTX checks ran under a card lease. Run the full suite after the bump. Stage the candidate in the release lane, repeat all 34 explains and compare its device code with both the compile gate and 2130.9.0.
8. [ ] **One card window** (bigcherry-4). Save the old graphs and logs during baseline timing. Before the new timing, compare old and new `debug-graph` on all ranks of the four layouts without helpers. For Flash-Next use `GET /graph`, rank receipts and helper traces in the old baseline and first new switch start. Codex-eng22 explains each changed selection before that layout proceeds to timing. Replace the recorded graphs in the same pull request. Use production plus `admission-wake` for the card candidate, excluding `exchange-park`. After graph capture, test a 27B return from RAM while two requests run. Show from the decline and successful retry logs that raw free blocks did not grow, reclaimable room grew and the return began before the second runner finished. Compare greedy output to a solo run and report cached tokens. Promote rad0151 in this PR only with activation, identity and second-model regression evidence from [RUM80](RUM80.md), otherwise leave it experimental. Run the comparison gate and the checks in Validation. Merge only after graph comparison and card review, then `pin-release`. Test `exchange-park` in a separate build and promote it in a later pull request.

**Part C: ROCm 10.1 (after step 6, on the ported 2.14.0 source)**

9. [ ] **Build the repeatable compiler** (bigcherry-2, card-free). First point the host's "10.1" SDK entry at `<work-root>/toolchains/rocm-10.1.0/install`; until then it stays as it is. Upstream's recipe from its Dockerfile, without Docker: rebuild only `libLLVM` from ROCm's compiler source at the commit our copy names, with upstream's pairing patch. Put it in a shadow copy of the toolchain; the original stays as it is. Prove it as upstream does: with pairing off, the same bytes as the stock compiler; with pairing on, two builds of one unit give the same bytes.
10. [ ] **Compare the kernels card-free** (bigcherry-2): three builds of our libraries and upstream's, 7.2.4, 10.1 stock (pairing off) and 10.1 repeatable (pairing on). For each kernel that a production layout selects: registers, spills to slower memory, waves, code size. List what got worse first.
11. [ ] **Compare on cards** (bigcherry-4), see Validation. Then one recommendation to the owner: stay, or move. A move is its own pull request.

**Close**

12. [ ] Release and Gate E. The release needs the owner's word, since releases are held.
13. [ ] Record the figures of the table below and close.

## Detailed Solution & Technical Design

### Order with other work

| Work | Order |
|---|---|
| #4045 (RSC44, keep what fits at stop) | Before part A. It changes the same cache functions |
| #4048 (MRC10, VTP36 closing) | Before part A |
| RUM78 (new fork host) | Beside it. Its daily watch is what will start the next assessment |
| Hy4.1-flash | Its own plan (codex-eng22). It needs the ported 2.14.0 source |
| GLM16 exchange grid | After the bump, on the new exchange code: 20, 24, 28, 32 and 36 rows |
| NCK23, RSC48, RSC56 | Their engine patches start from the new pin once part B is open |

### The cache decision (step 3)

**Ours stays.** The [comparison](../../../evidence/2026-12-29-rum79-radiance-2140/cache-comparison.md) (codex-rum64-212, reviewed by bigcherry-3) finds four things that 2.14.0 still lacks:

- The host tier copies every block that is still in VRAM, so host memory holds nothing extra until VRAM evicts. Our overlap does not.
- A saved file must hold the whole image. Ours saves the most recent conversations that fit.
- A layout whose first card keeps no cache gets no host tier.
- A model switch does not share one memory budget over models.

This is a decision on rules, from the source. No speed advantage over 2.14.0 is claimed.

| Part | Lines in 2.14.0 | After the port |
|---|---:|---|
| `core/mem/prefix.cpp`, `kvtier.cpp`, `prefix_file.cpp` | 3,680 | Built from our component instead of upstream's files |
| `core/runtime/tierexec.cpp` | 931 | **Upstream's file stays**, with one-line hooks for rank choice, strict check and prompt copies. It moves data and holds no rule about what to keep; upstream mends it often, and a copy would have to follow by hand |
| Headers, block keys, scheduler, admission | | Upstream's, with our hooks |

How the port is done:

1. Our three files start from **upstream's 2.14.0 text**, and our rules replace its functions there. Starting from our 2.13 text would lose upstream's repairs without anyone noticing.
2. First with copy-all, the rule closest to upstream's: the recorded request sequences give the same result as unpatched 2.14.0, and each difference is listed with its reason. Only then overlap.
3. Each changed upstream function in the three files is listed as taken or refused, with a reason. The comparison groups them; the list names them. `origins.toml` then follows every function of the three files, so that the next triage prints the same list by itself.
4. A cache file saved by the 2.13.0 release loads, or is refused with one clear line. The block key is unchanged in 2.14.0 (read in the source), so loading is expected.
5. `--reply-snapshot` keeps working where upstream allows it, and stays off. No production layout qualifies.

Before: 281 edits in ten patches, 48 of them in tests. The number left after the port is recorded; the aim is none inside an upstream function that decides what to keep.

### ROCm 10.1

**Toolchain.** The final 10.1.0 release is already unpacked under `<work-root>/toolchains/rocm-10.1.0`, beside the older 10.1.0rc2; both carry the same compiler commit. A small test program compiles with it for all three card types (checked 29 December, nothing run). The host's entry for "10.1" still points at the rc2 copy; step 9 changes it. `/opt` is not touched.

**The pairing note.** LLVM 24 does not pair instructions the same way on each compile. A source build therefore turns pairing off, which upstream puts at 1.4–3.5 % on FP8 prefill tiles. Upstream's image uses a patched compiler instead. A fair comparison needs that patched compiler too, or 10.1 would lose for a reason upstream has removed. ROCm 7.2.4 (LLVM 22) has neither problem.

**Two changes at once.** 10.1 brings another compiler and another runtime. Kernel replay separates them: 7.2.4 kernels and 10.1 kernels under one runtime first, if it loads both, then the whole 10.1 build.

**Why after the bump.** The bump is measured on the compiler of the present release, so that a loss has one possible cause.

### Making the next bump cheaper

| Bump | Patches repaired | Files upstream changed |
|---|---:|---:|
| 2.12.0 | 13 | 171 |
| 2.12.1 | 3 | 32 |
| 2.13.0 | 3 | 232 |
| 2.14.0 (trial) | 15, and 2 on tests or help text | 1,009 |

In the whole catalogue 48 edits fail: 13 in upstream's test files, 3 are added fields at the end of a structure, 17 are in the cache. Part A removes the first 16 for good; the cache decision is meant to remove most of the 17.

| # | Change | Where |
|---|---|---|
| 1 | No edit of an upstream test file. `patch-lint` refuses new ones, and lists those that remain with a reason | Part A |
| 2 | Added fields by the closing line, sizes derived. `patch-lint` refuses other forms (today it is a rule for the next time a patch is touched) | Part A |
| 3 | Triage reports everything in one run | Part A |
| 4 | The cache rules are ours alone, not a mix | Part B |
| 5 | The daily watch of RUM78 runs that triage when a new upstream version appears and opens an issue with the result. For 2.14.0 nothing noticed: the old host is unreachable and nothing watched the new one | RUM78 step 3 |
| 6 | Retire what upstream has: one patch now, two experimental 6900 XT kernels after a replay | Part B |

Item 5 is an addition to RUM78 and is agreed with its owner, bigcherry-2, before it is built.

The last step records for this bump: patches repaired, `pin-bump` runs, stops found after the first push, and hours from first port commit to merge. Target for the next bump of ordinary size: no repair in a test file or for an added field, and one `pin-bump` run.

## Code Samples & Guidance



## Files

Part A: `engines/radiance/patches/` rad0018, 0020, 0027, 0028, 0048, 0077, 0081, 0082, 0132, 0142, 0143, 0147; the `pin-triage` and `patch-lint` code under `tools/bigcherry/`; `docs/reference/build/PIN_BUMP.md`.

Part B: `engines/radiance/recipes.toml`, every `component.toml`, the patches named in step 3, `engines/radiance/components/kv-cache/`, `libr4d-bc/`, `libexchange/`, the bump-radiance skill, generated release records.

## Validation

**Part A, card-free.** The composed production source before and after differs only under `tests/`; the test list shows that each moved test still runs. A trial against 2.14.0 repeats the triage and shows the 16 edits gone. A new edit of an upstream test file is refused by `patch-lint` in a test.

**Part B, card-free.** Step 6. For the cache: the five points of the decision, and tests for shared roots when expiry pauses, changed media and history, cancelled restores, an empty first rank, a smaller host arena at reload and a copy that fails half way.

**Part B, cards.** The [comparison gate](RUM80.md) keeps one result folder across the checks. Estimates are for scheduling. Allow about 25 quiet minutes for missing old records, then 45–60 minutes of interruptible checks and about 40 quiet minutes for the five new timings.

1. Save old graphs and startup logs, then compare graph selections as in step 8. The stored XTX bands alone cannot show R9700 changes. Compare the Qwen4 and Flash-Next `prefill ring:` lines. Replay only selected kernels with changed device code on the XTX and R9700. Served comparisons cover multi-rank collectives.
2. Run the 27B admission case. Use `--checks quality,switch` for 27B and Flash-Next quality and a full-cache 27B → Flash-Next → 27B switch. For each layout without a reference, accept quality by name (`--accept LAYOUT/quality=RUM79`) only with matching replay bytes. A difference requires a reference. For NemoChonk, check a fixed greedy prompt against the old release and report any numerical change to the reviewer. Include a Glimmer image request.
3. Resume for speed at one and eight clients, long prompts and long context in one quiet start per layout. Run Flash-Next staging on and off only if its ring changed. Allow about 15 minutes per suspected loss for confirmation.
4. The R9700 prefill row for BF16 weights rounds differently in 2.14.0. In the five production models only the drafter of `qwen27b-tp3-long-q8` has weights of that form (31, all `dflash`), and KL with drafting off cannot see it. The gate's check of the 27B with drafting on covers it. If accepted tokens per step fall and the graph listing shows the row, run the same prompts with the old form against the new. A lower acceptance beyond the repeat spread brings the old form back.
5. After merge, in a separate experiment build, run two models in one engine, including the three-card 27B. Switch away from 27B and back. Check that all three cards free exchange memory while 27B is parked and that its answers match after it resumes. Record this check for promotion of rad0150.

In the switch, the folder has room for one and a half images and the last three conversations must come back. A layout that is confirmed slower gets a per-launch profile (start, end, barrier bit).

**Part C, cards.** The same 2.14.0 source built with 7.2.4 and with repeatable 10.1:

1. Kernel replay of the rows the production layouts select, on the XTX, the R9700 and the 6900 XT: output bytes and time. Kernels with other bytes are listed.
2. If the replay shows no clear loss: the comparison gate on the 10.1 build, against the results that part B stored, and KL where output bytes differ.
3. One hour of mixed requests on the four-card layout with no reset or stall, since the runtime changes as well.

The release of 2.14.0 does not wait for this part. If the replay already shows a loss that no compiler option removes, stop there and record it.

Gate E runs on the installed release.

## Effort & Risk

Large. The cache carries the risk: upstream rewrote the loops that our reuse rules live in, so a port can compile and still keep the wrong entries. The pressure run and the restart check are there for that. The second risk is chained launches, which changed in many kernels at once; earlier losses of this kind were found late, so the per-launch profile comes before any tuning. ROCm 10.1 changes every kernel and the runtime together, which is why it is measured apart and cannot hold up the bump.

## Standards



## Acceptance Criteria

- The pin is 2.14.0 in every source and record, and `pin-status` reports consistent.
- No production layout is slower than on 2.13.0 beyond the repeat spread, or the loss is named with its cause and the owner accepts it.
- No layout loses cached prefixes, restore after restart, or a working model switch.
- The cache decision is recorded with its reasons, and the port follows it: no rule of ours is left inside a loop of upstream's, and every changed upstream function in the three files is listed as taken or refused.
- rad0114 is gone; every other patch is ported, or dropped with a reason.
- Part A is merged, and the trial shows its 16 edits no longer fail.
- Triage reports all failing patches in one run, and a new upstream version starts it without a person, or RUM78 carries that step with an owner.
- ROCm 10.1 is compared with 7.2.4 using the repeatable compiler, and one recommendation with figures for each card type went to the owner. Moving to it is not needed to close.
- The cost of this bump is recorded beside the earlier ones.
- README, reference pages and performance tables state what changed.

## Notes

2026-12-29: assessment and trial done (bigcherry-3, bigcherry-4). No pin moved, nothing built, no card used.

2026-12-29: assessment and trial done (bigcherry-3, bigcherry-4). No pin moved, nothing built, no card used.

2026-12-29: the owner added ROCm 10.1 testing and the cache decision (relayed by the lead).

## Change Log

- 2026-12-29T01:16:00.065720+00:00 (created-by): Created by bigcherry-3
- 2026-12-29T01:17:09.320601+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-29T01:18:18.825448+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-29T02:45:08.751458+00:00 (updated-by): Updated: section:validation
- 2026-12-29T03:09:09.449170+00:00 (updated-by): Updated: section:steps
- 2026-12-29T03:13:00.419546+00:00 (updated-by): Updated: section:steps
- 2026-12-29T03:21:56.068154+00:00 (updated-by): Updated: section:steps
- 2026-12-29T03:45:59.909825+00:00 (updated-by): Updated: section:steps, section:validation
- 2026-12-29T03:57:18.375009+00:00 (updated-by): Updated: section:steps
- 2026-12-29T05:00:44.951563+00:00 (updated-by): Updated: section:steps, section:validation
- 2026-12-29T10:43:58.801769+00:00 (updated-by): Updated: order=1
