---
id: RSC59
order: 0
plan: run-serving-configuration
state: pending
created-at: '2026-12-24T20:43:14.192463+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P1
---

# Turn per-model features into defaults that new models get without regression

## Description

Owner, 2026-12-25: are our features mostly model specific; if so, plan what can be made generic so that all models and new models get them without regression.

First survey (from the six main layouts' files and the feature report; not from runs). Most mechanisms are generic, but each layout switches them on by hand, so a new model starts without them.

- Generic mechanism, set in some layouts only: overlap RAM cache method, early prefix publication and checkpoint draft window (27B); pipelined prefill and prefill governor (27B); block draft verification (Glimmer, NemoChonk); 16/8 cache (27B, Glimmer two-card); prefill interleave (different value per layout).
- Generic in intent, tied to a model's shapes: kernel rows (head count, width, weight format), per-card splits (tp-ownership, expert-split), helper rows, draft depth.
- Specific to one architecture: reply parsers, Qwen4 device tables and GDN work, Glimmer's overlapped prefill, the engine's per-architecture code.

The feature report marks features 'not proven' per model, so today there is also no per-model record to guard against a regression.

## Steps

1. Feature table and classes (item 1), with evidence for each entry: bigcherry-3.
2. Design of capability-derived defaults and the gate (items 2 to 5), in this item; review; owner sees the list of defaults that would change.
3. Implement the report first (what is on, what is off and why), then move features to defaults one at a time, each behind its gate.
4. Try the onboarding on the next new model.

## Detailed Solution & Technical Design

Analyse, then design. No code before review.

1. A table of every feature: mechanism, what decides whether it can work (card, shapes, format, rank count, helpers, drafter), where it is set today, and its class: default everywhere, default when a named capability is present, per model by measurement, or architecture code.
2. Defaults derived at start from capability, not from model names: the engine or bc-serve asks what the model and cards support and turns the feature on; the layout only overrides. Every start prints what is on and why something is off (builds on the RSC55 settings report). A missing kernel row turns a feature off with a named reason, never a refused start.
3. No-regression gate for flipping a default: per model, old against new default with the same replies or KL, step time at 1 and 8 clients, long-prompt time and memory; a default flips for a model only where the record shows no loss.
4. New model onboarding: one command that lists what the model gets by default, which rows are missing, and runs the small gate.
5. Kernel rows: which row families could be generated for any head count and width instead of listed per model.

Rules: no model-name literals in code paths; no per-version fingerprints; no hand-picked constants; production layouts change only on the owner's order.

## Code Samples & Guidance



## Files



## Validation

For each default moved: the gate record for every model it reaches; layouts that do not get it keep their effective settings, shown by comparing the start report before and after.

## Effort & Risk



## Standards



## Acceptance Criteria

- [ ] Every feature is classed with the condition that enables it
- [ ] Defaults come from capability; no layout needs to name a generic feature to get it
- [ ] A start states what is on, what is off and why
- [ ] Each default flipped has a per-model record with no regression
- [ ] A new model gets the generic features with no layout edits, shown on one model

## Notes



## Change Log

- 2026-12-24T20:43:14.192463+00:00 (created-by): Created by agent
- 2026-12-24T20:43:25.366711+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:validation, section:acceptance_criteria
