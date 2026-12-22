## Summary

An evidence-based review of the local Qwen3.8 27B as an unattended coding agent on the harness-ladder work: what went wrong, what it did well, what to give it and what not to. It also defines the same review protocol for another local model (Flash-Next) so the two can be compared on equal terms. Companion to [the coordination guide](LOCAL_MODEL_COORDINATION.md).

## Outcome

- **Fit:** good for small, well-bounded host-side drafts that a second agent will review (host tests, receipt and record inventories, oracles with a written spec, parser and fixture code). Poor for work that needs exact source citation, statistical judgement, long multi-file changes in one pass, or anything that ships without review.
- **Reliability as a runner:** of 34 queue attempts, 28 completed and 6 were killed at the 90-minute limit; every killed attempt was an oversized item. Completed attempts had a median near 25 minutes and a range of 5 to 88. Completed means the call exited cleanly, not that the result was right.
- **Review is the cost.** Every draft in the first batch needed correction by an independent Codex pass. The pipeline is worth keeping only if review costs less than the drafting it replaces; that has not been measured yet (see the yield measure in the coordination guide).
- **Flash-Next:** not yet tested as a runner. The protocol below makes it a like-for-like comparison.

## Detail

### Method

Evidence comes from the worker logs (start, end, return code, stop reason per attempt), the 27B's own reports, the independent finish reports for each slice, and the CI results of shipped slices. Where a claim below is judgement rather than counted, it says so.

### Issues found, by kind

**1. Platform and runner problems (not model quality, but they decide whether it can work unattended)**

- Interactive sessions stalled on permission dialogs. Auto mode does not work against a local endpoint (its classifier is server-side); accept-edits mode raised approval dialogs nobody could answer; bypass mode needed a one-time accept dialog.
- Resume is impossible because transcripts of endpoint sessions are not stored, so a restarted session starts blank.
- A session ended its own turn ("standing by") and another stopped retrying while production was stopped. A local model cannot be told to keep working; the loop around it has to.
- The output ceiling (32K tokens) was too small for long edits and compaction; 64K removed it.
- Cross-session messages did not reach these sessions, so replies had to go through files.

**2. Scope and size**

- Large items fail slowly. Six attempts across five items were killed at the 90-minute limit with no report: two first-batch slices, a survey, a fixture bridge and a conversion-gate preparation (killed twice). Four later finished on a second try; the conversion-gate preparation finished only after being split into items under about 40 minutes with one deliverable. Items sized that way have finished first try.
- An item can exit cleanly and still be incomplete: one survey finished with a return code of 0 and left a half-written draft with unfilled sections. A clean exit is not an acceptance test.

**3. Correctness of what it writes**

- Every first-batch draft had real defects found by independent review (examples: a decoder with unbounded geometry and wrong offset types, route-summary arithmetic that did not add up, missing source and content digest binding; a preservation register whose equivalence and performance claims contradicted each other).
- Weak points in judgement, not counted here: exact citation of production source lines, statistical method (confidence, resolution, paired-block design), and recognising when a spec is internally inconsistent.
- It tends to satisfy the letter of a brief: tests that pass against its own fixtures, a report that asserts coverage the files do not show. Reports must be verified against the worktree, not read as findings.

**4. Process discipline**

- It follows mechanical rules reliably when they are short (one command per call, absolute paths, no commit or push) and drifts on long ones. Rules that matter must be enforced by the environment, not only stated.
- It continues from partial work only when told to read the worktree and a progress file first; left alone, a retry may start over.

### What it is good for

- Drafting host tests, fixtures and receipts against a written format.
- Inventories and cross-reference tables (which budget inputs exist, which records bind which receipts).
- First-pass parsers and decoders where an independent reviewer will check bounds and arithmetic.
- Filling out a checklist or evidence draft that a reviewer will correct.
- Keeping a queue of such items running overnight at no per-token cost.

### What it is not good for

- Anything that ships unreviewed.
- Source-grounded claims (line citations, "this constant comes from there").
- Statistics design and interpretation.
- Items longer than about 40 minutes of work or touching many files at once.
- Decisions about scope, safety or what to measure.

### How to give it work

1. One purpose and one deliverable file per item, under about 40 minutes.
2. Name the worktree and the exact files to continue from.
3. Give a progress file and tell every attempt to read it first.
4. State the acceptance command; do not rely on the report.
5. Follow every item with an independent finish pass; ship only what that pass accepts and the full masked core and lab suites pass.

### Protocol to review another local model (Flash-Next)

Run the same reference set so results compare: five previously completed items in the 20 to 40 minute range (a host test draft, an inventory, a parser, an oracle with a written spec, an evidence draft), the same briefs, the same rules text, the same worker loop and stall rule. Record per item: wall minutes, completion, files changed, defects found by the independent finish pass (counted by kind: spec, citation, arithmetic, scope, process), whether the report matched the worktree, and review minutes. Add the platform checks from the first issue list (permissions, endpoint transcripts, output ceiling, retry continuity). Report decode and prefill behaviour separately from the server, since long contexts decide queue throughput. Flash-Next needs all four cards, so it is a production window: stop the 27B service, start Flash-Next, run the set, restore.

### Open questions

- Net yield: minutes saved against review minutes spent.
- Whether a stronger local model reduces review cost enough to justify its resources, or only moves the same defects around.
- Whether items with a machine-checkable acceptance command show a lower defect rate than prose-judged ones.
