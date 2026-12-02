# RUM19 F3: verified wire and ownership notes, and the host-only test design v2 with its independent reviews

Preserved from task scratch (paths replaced by placeholders; the files are otherwise as written). GPU-free reading and design; nothing here ran on a card.

| File | What it is | Status |
|---|---|---|
| `f3-wire-verified.md` | Check of the draft table of the engine/helper wire (Request v26, Route, `done_sequence`, combine plane) against the moe-remote source: 362 cites resolved; verdicts VERIFIED / WRONG / UNVERIFIABLE with three corrections and three missed items (which fields are real IPC, the publish kernel traps, completion is one system-release word compared for equality) | read-only verification |
| `f3-ownership-verified.md` | The same check for the ownership/transport draft (admission ledger, owner generation, stream/event types) | read-only verification |
| `f3-test-design-v2.md` | Host-only red/green test list (27 test entries A1 to G6, each naming the mutation that turns it red), revised for the first review and for rad0091, F2 and the F2s facts | design, not implemented; **not** an F3 result |
| `review-f3-test-design-v1.md` | Independent review of v1: four PARTIAL and one WRONG citation, four tests without a named mutation | review |
| `review-f3-test-design-v2.md` | Independent review of v2: every test names a mutation (PASS), host-only (PASS with the C2 scoping correction); lists what it did not re-verify | review |

Facts to carry forward, as corrected after these notes were written: the F3 slice-1 test count is **154 checks** (completion 23, delayed replay 71, cancellation 60; 15/15 CTest with 12 existing CPU suites), not 155; F3 slice 1 (the host contract tests, 154 checks, and the tested helper publish-gate predicate) is MERGED (#2083); only the later route-contract slice (route-contract header and test, mailbox declaration edits) is unmerged, in a task worktree; the F2s device spike (`../2026-12-03-rum19-f2s-device-spike/README.md`) ran libr3d and found the M = 129 tail failure, so F3 must size result slots to the band height and test `done_sequence` itself. CPU stream tests do not prove AQL IPC or performance.
