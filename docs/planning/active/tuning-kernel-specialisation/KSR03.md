---
id: KSR03
order: 0
plan: tuning-kernel-specialisation
state: pending
created-at: '2026-12-21T12:44:35.247462+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
---

# Refactor kernel libraries and retire redundant implementations

## Description

Migrate noncompliant implementations to native Radiance extensions/plugins/kernel libraries where possible. Existing RUM26/32/55/62 retain scoped ownership.

## Steps

Move shared format/hardware kernels and model/architecture-specific operations into appropriate libraries using upstream registration. Include upstream code rather than copy where practical. Consolidate duplicates, migrate callers and retire superseded code after validation. Keep justified performance patches; no parallel selector.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

engines/radiance/components, patches, recipes/configs, docs/evidence and owning plans

## Validation

Existing qualification and regression gates; lease before GPU work.

## Effort & Risk



## Standards



## Acceptance Criteria

Selected/issued row proof, numerical parity and leased performance gates; redundant code removed with evidence; exceptions documented.

## Notes

## Change Log

- 2026-12-21T12:44:35.247462+00:00 (created-by): Created by agent

## Reviews

- RV9847
