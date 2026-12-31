---
id: ENG38
order: 45
plan: tuning-radiance-engine
state: pending
created-at: '2026-12-31T11:24:34.956911+00:00'
breadth: ''
skill: advanced
created-by: agent
work: M
priority: P3
---

# Assess Agnes 3.1 Pro for BigCherry deployment on mixed RDNA cards

## Description

Future feasibility study requested from the [LocalLLaMA discussion](https://www.reddit.com/r/LocalLLaMA/comments/1yy0yab/agnesaiagnes31pro_moe_147b_a83b/). The [Agnes AI model card](https://huggingface.co/Agnes-AI/Agnes-3.1-Pro) describes a 147B language model with about 8.3B active per token, a separate 51B host n-gram table, vision and a million-token context. Assess text serving first. Keep this separate from [Hy4.1](../run-hy41/HY01.md). No weight download or deployment in this investigation.

## Steps

1. Pin the publisher revision, license, config, tokenizer, template and tensor index. Check Radiance and available conversions. Compare the looped layers, independent recurrent and sparse cache states, residual mixing, routing and n-gram indexing against the actual runtime. Identify reusable Hy4.1 code and missing kernels per role.
2. Budget mixed precision weights, scales, pinned n-gram memory, expert spills, staging, workspaces, OS reserve, KV and recurrent state at 32K and 1M. Price BF16 and quantized alternatives separately. Compare three tensor devices with a four-device layout that assigns whole experts through configuration. Account for link traffic and concurrent clients.
3. Recommend proceed, defer or reject. If feasible, scope a separate pilot with short text and logit parity, tool calls, cache restore and pressure, then 1/4/8-client prompt and generation measurements. List vision and video requirements separately.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

Read engines/radiance/recipes.toml, engines/radiance/components/, layouts/radiance/ and tools/lab/hy41/. Record the assessment here or link a report in docs/evidence/.

## Validation

Reconcile parameter counts and memory calculations with pinned publisher metadata. Cite a kernel, supported operator or gap for each required role. Distinguish estimates from measurements.

## Effort & Risk



## Standards



## Acceptance Criteria

A linked support matrix, per-device and host budgets including headroom, and a documented deployment decision with an explicit next step or blocker.

## Notes



## Change Log

- 2026-12-31T11:24:34.956911+00:00 (created-by): Created by agent
- 2026-12-31T11:25:15.035445+00:00 (updated-by): Updated: order=45
