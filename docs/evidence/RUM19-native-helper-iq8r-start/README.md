# Native IQ8R helper integration

Status: **WORKING** — exclusive four-GPU Qwen4 start and all four temperature-zero
canaries pass after correcting the native activation binding. Broader heat, model
quality and production qualification remain open.

The helper now recognises IQ8R from the container encoding (signed INT8 codes,
BF16 scales per 128 columns, fwht128). Its existing layout/upload owner uses the
native provider's layout contract; no second weight loader was added. The common
`enqueue_lane` dispatch selects native Ctx/MoeQ for IQ8R. W4NL64 and block-FP8
retain their Runner execution and prequeued lane loops.

The native program borrows the helper's generation-scoped resident views through
Radiance's ResidencyTable. Unowned route IDs are rejected before issue. Native
weight tables require every entry to have a pointer, so unreachable entries are
padded with a borrowed resident view of the same geometry. No unowned weight is
loaded. IQ8R lanes issue after publication to bind the actual layer/generation,
using native streams/events and the existing mailbox completion word. The engine
publishes its existing native rotated INT8 activation pair; the former IQ8R-only
E4M3 materialization is removed. The mailbox accepts both native operand types.

The promoted executor retains 139 of the 149 scratch candidate lines and is
178 lines including native residency binding. Other additions connect that
program to the existing loader, request lifecycle and format contract. No IQ2
executor, selector flag, transport sidecar or replacement W4 arithmetic was added.

## Executed gates

- Engine-graph worker and mailbox compilation succeeds, including the
  experiment-composed graph with the typed INT8 publication patch.
- Scoped moe-remote host tests: 56/56 pass, including factory binding.
- Masked core/lab: 1,220 passed, 19 skipped, 437 subtests, 439.24 seconds.
- Layout/coupling checks: 15 passed, 15 subtests.
- Actual worker harness on gfx1030 and gfx1201: Qwen4 D2048/F512/E256/top-k8,
  two loaded experts per tested layer, two distinct layers, rows 1/8/512.
  The fixture uses native RAD weights, the production loader, enqueue dispatch,
  mapped mailbox request/result, native event timing and completion word.
  All six scalar join comparisons pass the existing relative-L2 < 0.005 gate.
  Five have zero error; the final layer/512-row case has relative L2
  0.00020911818 and maximum absolute error 2. Both GPUs have identical output
  hashes for all six cases. This is the worker harness scalar join gate, not a
  claim that every cell satisfies the earlier scratch F1C projection envelope.

A further gfx1030 run used the actual converted candidate checkpoint, loading
experts 0/1 through the same worker loader for trunk layer 0 and MTP layer 40.
Rows 1/8/512 all pass the same scalar gate: maximum relative L2 0.00075475889,
maximum absolute error 0.001953125. This tests actual checkpoint plane loading
and expert arithmetic with synthetic activations, not model-quality inference.
Its scratch driver omits fixture generation/deletion and preserves the checkpoint.
See `gfx1030-real-payload.txt`.

Compact per-case outputs are in `gfx1030-worker.txt` and `gfx1201-worker.txt`.
The device times are individual cold requests with concurrent host builds;
they are information only, not a throughput or latency qualification.

## Actual startup attempt

Built an experiment-composed native bundle with `qwen4-converter-bridge`,
source slice `972d0c2798ba8415697de849dfd12db8`, build source key
`a95810c6f674b070f16b0b4706acdb93`, build plan
`d9dbc35c9c994c49eb4ed89e674ed4f5`. FFmpeg remains enabled. The official
campaign API's explicit dirty-development override was used; the installed
release was not changed. The graph's worker/mailbox targets were refreshed after
implementation fixes.

Requested topology: two XTX engine ranks, R9700 helper and 6900 XT helper,
INT8 KV and MTP as in the existing RSC35 target. No measured Qwen4 heat exists.
The startup diagnostic used an explicitly unmeasured neutral initial seed:
zero counters, sized from the actual candidate expert count and the shared
protocol layer bound. It is not recorded routing heat or cold-first evidence.
The tracked diagnostic YAML names that local seed through a bundle placeholder;
the executed local arm supplied its actual scratch path.

Initial configuration refusals (list authored as a scalar, missing heat, empty
heat) were corrected before the measurement attempt. The actual owner then
admitted the candidate's IQ8R expert descriptors and selected helper ownership.
Measurement failed during R9700 lane preparation: another live installed-release
Radiance session held 31.47 GiB on that card. The native allocator reported zero
bytes available for a 273.19 MiB lane arena. This is an observed external-memory
blocker, not an IQ8R numerical refusal. The lease service subsequently showed
that other session owning GPUs 0–2. Its processes were not stopped.

The attempted owner exited 97 after 4.481659 seconds; stop exited 0 and its child
records all show exited. No engine reached running, no temperature-zero answer
was produced, and no seconds-to-running or exclusive VRAM peak is available.
The raw shared-card VRAM sample includes the unrelated session and is unsuitable
as this helper's memory measurement.

Raw commands, logs, failed session records and reproducibility inputs are retained
under `work/native-helper-iq8r-start`. The earlier scratch proof remains preserved.

## Remaining changes / re-entry

1. Obtain an uncontested lease for the XTX pair and R9700, then repeat the exact
   four-GPU measuring start with the final experiment bundle.
2. Fix any remaining real startup or runtime issue and complete temperature-zero
   canaries plus a clean stop; retain actual loading, memory and timing receipts.
3. Replace the neutral diagnostic seed with recorded Qwen4 routing heat and
   qualify ownership/residency, MTP and model quality before production acceptance.

No push, PR, merge or worktree cleanup is authorised by this pass.

## Pass38 exclusive GPU window follow-up

The initial uncontested attempt reached declaration and exposed a real binding
bug: a rotated INT8 trunk feeds the routed arm through `w.h`, leaving `w.hr`
absent. Publication now borrows MoeQ's already selected `gin_q/gin_s` instead
of assuming `w.hr.q8/s8`. This replaces three lines with three lines; no new
quantizer, executor, loader, selector or production component. The error message
now names activation planes without assuming E4M3.

First exclusive attempt: owner97, stop0, elapsed5.496813250007108 seconds.
The official experiment-composed rebuild succeeds with FFmpeg ON; source
`9912fdd886f69ea0f89b4ffe748bc7dc`, build
`0f4748e5ac36c453db3ce3266b6f4211`. Scoped patch mechanics tests:2/2 pass.
Canary checker mocks: good exits0; loop and garbage each correctly exit1.

Corrected session6 holds all four cards only for start + canary + stop.
Owner-to-running: **156.43219168600626 seconds**, including two native memory
planning attempts and final loading. Total lease-command execution:
160.16789679485373 seconds. Final engine reports loaded in55.1 seconds.
INT8 KV, three speculative MTP tokens, two XTX engine ranks and both native
IQ8R helpers remain enabled. The neutral unmeasured initial heat is unchanged.
R9700 owns9838 experts,6900XT658 across41 layers. Actual helper traffic:
R9700 served3822 requests/19968 rows/157247 routes;6900XT490/1318/8945.

All four temperature-zero, max96-token canaries pass every checker gate:
Paris (length),2 apples (stop),photosynthesis sentence (stop),42 (stop).
See `window-canary.json`. These are serving checks, not BF16 parity or broad
model quality qualification.

Peak aggregate host process-family RSS: **30,903,775,232 bytes**. This is the
maximum summed VmRSS of the owner and descendants, including planning/loading;
shared pages may count more than once. Host RSS cannot be assigned separately
to cards: both XTX ranks share the engine process. No per-card host peak is
claimed. Samples run every0.1 seconds plus status-loop samples.

| Card | Peak VRAM bytes | Idle baseline bytes | Exclusive peak minus baseline bytes |
| --- | ---: | ---: | ---: |
| gpu0 XTX | 2347741184 | 27959296 | 2319781888 |
| gpu1 XTX | 2347745280 | 27959296 | 2319785984 |
| gpu2 R9700 | 32879755264 | 59924480 | 32819830784 |
| gpu3 6900XT | 16922812416 | 17199104 | 16905613312 |

These are sampled high-water values across the whole command, not allocation
accounting or steady-state use. All cards were uncontested. Stop and owner exit0;
all recorded children exited. After release no KFD PID remained and all four
cards returned exactly to their baseline. Raw session5/session6 logs, composed
build, runner and commands are preserved under the existing raw root. See
`window-receipt.json` for hashes and exact measurements. Earlier failed-attempt
receipt remains historical; this section and window receipt supersede its startup
status. No push, PR, merge or task cleanup performed.
