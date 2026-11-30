---
id: PWR18
order: 0
plan: run-power-efficiency
state: completed
created-at: '2026-11-30T06:42:40.758213+00:00'
breadth: ''
skill: ''
created-by: agent
work: M
priority: P1
---

# Remove power qualification receipts: a profile setting within the card's range applies directly (readback, journal and restore stay)

## Description

Owner 2026-11-30: qualification receipts are 'an overhead that just complicates things'. A start applies a profile setting only when an earlier apply of exactly that setting on the same board read back and restored exactly (the receipt); otherwise it runs at stock with a warning and needs `bc-serve power-approve`. The receipt proves a card accepts a setting, not that it is stable: the R9700 -125 mV setting had a receipt and hung under load (docs/evidence/2026-11-30-r9700-undervolt-hang). Every start already checks the probed range and the gfx1100 voltage/clock pairing, reads each written control back, keeps a journal and restores the originals at stop.

## Steps



## Detailed Solution & Technical Design

Remove the receipt requirement and everything that exists only for it: the qualified_by lookup and the unapproved-to-stock downgrade, `bc-serve power-approve`, --qualify-power, the receipt matching code, its docs, tests and plan text. Keep journals, recovery, the probed ranges, the pairing rule, readback and restore. Receipts as a record of what ran may stay only if something reads them; otherwise delete them (no legacy readers). Same in the Python platform tooling if it gates on receipts.

## Code Samples & Guidance



## Files



## Validation

Card-free tests for apply without a prior receipt, out-of-range refusal, readback failure rollback; one real start applying efficient from a work root with no receipts.

## Effort & Risk



## Standards



## Acceptance Criteria

A start with a profile whose settings are within the cards' probed ranges applies them with no prior step; a setting outside the range or failing readback still refuses or rolls back; no receipt code or command remains.

## Notes

2026-11-30 done in #1955 (bigcherry-2): receipts, power-approve, --qualify-power and the unapproved downgrade removed; ranges, pairing, readback, journals, recovery and restore kept; per-run power records kept for recovery and diagnostics. Shipped in bc-radiance-2031.3.0; checked on cards: the new efficient applied with no approval step and restored (docs/evidence/2026-11-30-27b-power-matrix).

## Change Log

- 2026-11-30T06:42:40.758213+00:00 (created-by): Created by agent
- 2026-11-30T06:42:53.776930+00:00 (updated-by): Updated: section:description, section:detailed_solution, section:validation, section:acceptance_criteria
- 2026-11-30T10:08:25.697539+00:00 (updated-by): Updated: section:notes
- 2026-11-30T10:08:31.349182+00:00 (state-transition): State: pending → completed
