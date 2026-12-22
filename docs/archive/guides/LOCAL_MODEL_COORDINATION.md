## Summary

How the lead agent, a Codex coordinator and two local 27B workers share the RUM16/RUM19 harness-ladder work, why it is built this way, what it has produced so far, and what would make it better. The setup lives in scratch (outside Git); this guide is its description so it can be rebuilt, audited or retired.

## Outcome

- Host-only slices of the harness ladder (H01–H13a, the KAB items) are drafted by local 27B workers, finished and reviewed by Codex, and shipped by the coordinator, while the lead keeps production, GPU windows, releases and decisions.
- The pipeline ships several slices per day without the lead hand-driving each step. It has not yet produced a native migration step: the ladder is measuring equipment, and the first matched device measurement (one gfx1030 pilot) only just ran. Judge the system by that, not by the number of merged slices.
- Review is not optional. In the first batch every 27B draft had real defects (statistics, source citations, scope). No 27B output ships without an independent finish pass.

## Detail

For what the local 27B is and is not good at, see [the agent review](LOCAL_MODEL_AGENT_REVIEW.md).

### Why this exists

The ladder is many small, mostly host-side slices: oracles, fixtures, receipts, analyzers, record keeping. That is slow for one agent and cheap for local models, which cost nothing per token but are weak at exact citation and long multi-file work. The aim is to keep the local GPUs' 27B busy with drafts, spend stronger models only on review, and let the lead spend its time on decisions that need judgement or hardware.

### Roles

| Role | Does | Does not |
|---|---|---|
| Lead (Claude session) | production stop/start and GPU windows, releases, Gate E, user decisions, final say on scope, the measured budget | draft slices |
| Coordinator (Codex, resumed session) | surveys queues, PRs and worktrees every ~20 minutes; queues 27B items; starts Codex finish passes; ships finished slices one at a time; fixes CI failures; records state | touch production, GPUs, release PRs, worker scripts or permissions; decide open owner questions |
| 27B workers (two) | draft one small slice per item in its own worktree, host-only | commit, push, ship, use GPUs, read their own queue |
| Codex finish passes | independently review a draft against its brief, fix defects, run mutation checks and the full masked core and lab suites, report ready or not | ship |
| GPT via the gateway | detailed review on lib work, one request at a time | implement |

### How the pieces work

**Queues.** Each worker reads one queue folder. An item is a prompt file that names its worktree(s), its deliverable files, and the rules (one simple command per call, absolute paths, no commit or push, no machine names or host paths in files). Items sort by file name; adding one is dropping a file. A `PAUSE` marker stops new items and a `.busy` marker shows a call is running.

**Worker.** Each item runs as one non-interactive `claude -p` call against the local 27B, with bypass permissions and a 64K output limit. The worker retries on failure. A first version killed any call at 90 minutes; the current version tells every attempt to continue from the item's worktree and a progress file, and stops a call only after 45 minutes with no file change (or a 240-minute ceiling). Both thresholds are hand-picked and should be derived or tuned from data.

**Coordinator.** One long-lived Codex session is resumed each pass (it keeps its own context and compacts itself); a state file is the durable record, the lead's window into it, and the fallback when the session is lost. The session is restarted fresh every twelve passes. It runs inside the Codex remote-control daemon so a human can read it and message it.

**Windows.** Production serves the 27B workers, so stopping it is coordinated: the lead pauses both queues, waits for running slices to end, stops production, runs the GPU tests, restarts, waits for health, resumes. Each slice is a fresh call, so nothing carries a huge prefill across a restart. Production holds a lease on its three cards only, which leaves the fourth card (gfx1030) free for short single-job tests by the coordinator.

**Shipping rule.** A slice ships only after the full masked core and lab suites pass, not just the lab suite. The first two ships missed core and failed CI for real reasons.

### What went wrong on the way (so it is not repeated)

- Interactive 27B sessions stalled on permission dialogs, auto-mode classifier refusals, connection errors and self-ended turns. Queue workers replaced them.
- Fixed 90-minute kills threw away working sessions on items that were simply too big. Items are now sized under about 40 minutes with one deliverable each.
- Production was stopped while workers needed it. The pause-and-wait window script exists because of that.
- A generated review id clashed with one already on main more than once; the recipe is to keep main's file and create the review again.
- Machine paths in evidence tripped the forbidden-term guard; committed text uses work-root placeholders.

### What I would do with more time

1. **Put the machinery in the repository.** The worker, queue, window and coordinator scripts live in scratch. Move them under the lab tools with tests and a disposition entry, so they survive scratch cleanup and get reviewed like everything else.
2. **Typed queue items.** Replace free-text prompts with a small schema: worktree, deliverable files, acceptance check (a command that must pass), time budget. A worker can then self-check and the coordinator can verify without rereading prose.
3. **Derive the thresholds.** Replace the 45 and 240 minute constants with the observed distribution of item durations and server activity; stop on server-side silence, not only file mtime.
4. **Automatic splitting.** When an item times out, the coordinator splits it from the partial worktree instead of by hand.
5. **Measure the yield.** Record, per slice, 27B minutes, Codex review minutes, defects found and whether it shipped. Without that, "keeps the 27B busy" is unfalsifiable; the pipeline is worth it only if net review cost is below the drafting it replaces.
6. **A pre-ship gate in one command.** Core, lab and docs suites plus the disposition and model-constant guards behind a single script, so no slice ships on a partial run.
7. **A window scheduler.** Today the lead picks windows by hand. A script that collects GPU test requests, batches them, and runs the stop, test, restart, health cycle with a bounded outage would remove the judgement call.
8. **A dashboard.** One page for queue depth, items per day, review defects, open PRs, window history and escalations, instead of reading a state file.
9. **Isolation.** Per-worker worktree roots and automatic worktree finish after merge, so the worktree count does not grow into the hundreds again.
10. **Reconsider what is delegated.** Local models are good at host tests, receipts and inventories, and weak at statistics and exact citation. Narrowing items to those categories would cut review cost.
