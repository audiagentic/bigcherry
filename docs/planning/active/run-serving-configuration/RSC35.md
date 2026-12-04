---
id: RSC35
order: 0
plan: run-serving-configuration
state: pending
created-at: '2026-12-04T06:22:51.347579+00:00'
breadth: ''
skill: ''
created-by: agent
priority: P1
work: M
---

# Temporary Qwen4-35B-A3B RAD conversion bridge pending upstream support

## Description

Owner confirmed Qwen4-35B-A3B, not Qwen3.6. Isolated experimental branch; reuse qwen4exp only after exact source/tensor/semantic checks. No production promotion. Retire bridge when upstream native Qwen4 passes same checkpoint tests.

## Steps

A Verify official pinned checkpoint, metadata, tokenizer and tensor mappings. B Add narrow opt-in importer alias and INT8 recipe; test patch, unchanged Flash-Next, unsupported geometry. C Plan-only with verified shards, matched converter, explicit compatibility tokenizer/template, BF16 KV and small context. D Convert candidate, validate complete weight mapping, tokenizer, RAD metadata and BF16 reference parity before serving. E Compare upstream native when available; reconvert rather than assume bridge RAD compatibility.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Patch anchors against pinned Radiance 2.4.1; host regression; plan-only receipt; leased TP1/TP2 actual kernel and reference tests. GQA8 sparse, MTP, vision and compressed KV independently qualify; no NVFP4 KV dependency.

## Effort & Risk



## Standards



## Acceptance Criteria

Candidate converter passes full checkpoint mapping, tokenizer tests, numerical inference and Flash-Next regression before any promotion. Upstream supersession requires repeat of gates and explicit retirement of bridge. Missing or unsupported rows remain blocked.

## Notes

Revision 849378c8db0d4537b7c6731738147378729d8920; no RUM19 legacy helper changes; RSC34 remains historical Qwen3.6 scope.

## Change Log

- 2026-12-04T06:22:51.347579+00:00 (created-by): Created by agent
