---
id: RSC33
order: 0
plan: run-serving-configuration
state: completed
created-at: '2026-12-03T00:21:36.678407+00:00'
breadth: ''
skill: ''
created-by: agent
work: S
---

# Remove obsolete automatic host KV pool and concurrency thresholds

## Description

Apply owner revision: size auto from host room and block geometry; retained history is independent of concurrent sessions. Migrate manifest and admission caps, tests and documentation.

## Steps



## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Fix2 rebuild passed for all serving component targets using nice -n 15 and -j4. All 43 serving CTest tests passed in 150.25 seconds, zero failures, GPU devices excluded. Model-constants and docs-catalog pytest guards: 16 passed. git diff --check and Ledger sync passed without warnings. Both measurement tests cover wire maximum acceptance, maximum+1 named rejection, zero acceptance, and above-concurrency history. Owner explicitly requires no commit/push.

## Effort & Risk



## Standards



## Acceptance Criteria

Preserve auto sizing and above-concurrency history acceptance. Both measurement publishers accept 2^53-1 retained tokens and reject 2^53 with a named error, using the same derived bound as sizing. Ledger minimum comment describes one block. Serving rebuild/tests and both requested guards pass.

## Notes

Owner revision removes the pool-plus-one rule, which had no recorded rationale. Useful cap derives from checkpoint slots times full context for recurrent/window state; pure paged KV has no finite history cap. All sizes also respect host room and exact manifest byte representation. Manifest retention and P1/native measurements no longer clamp or refuse retained history by concurrency. Documentation updated. Scratch report contains command and log references; no GPU performance or hardware validation claimed.

R8 follow-up restores wire uint retention bounds using a shared binary64-derived ceiling, tests max acceptance and max+1 rejection, and corrects the one-block minimum comment. Owner requires no commit or push.

## Change Log

- 2026-12-03T00:21:36.678407+00:00 (created-by): Created by agent
- 2026-12-03T00:22:38.837381+00:00 (state-transition): State: pending → in_progress
- 2026-12-03T00:29:59.556177+00:00 (updated-by): Updated: section:validation, section:notes
- 2026-12-03T00:30:04.646707+00:00 (state-transition): State: in_progress → completed
- 2026-12-03T00:56:02.923924+00:00 (state-transition): State: completed → in_progress

## Reviews

- RV4943
- 2026-12-03T00:56:42.223881+00:00 (updated-by): Updated: section:notes
- 2026-12-03T01:01:08.818191+00:00 (updated-by): Updated: section:validation, section:acceptance_criteria
- 2026-12-03T01:01:13.843057+00:00 (state-transition): State: in_progress → completed
