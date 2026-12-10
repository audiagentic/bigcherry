# Device-owned native weight tables (experiment)

## Summary

An explicit one-time claim transfers native pointer table updates to a device-only, single-stream caller while leaving the allocations and kernel selection in the native context.

## Outcome

Card-backed static-generation fixture and helper-only serving screen passed; see SUMMARY.md and the linked evidence. No production activation or full integrated runtime claim.

## Detail

The patch is an opt-in prerequisite, not the prequeue worker itself. Claim only after a warm step and quiescence; retain the resident weight generation through the last queued completion. Do not combine with host rebinding, direct weights, additional lanes, host-domain work, stagers or live generation turnover. The managed caller is a separate integration gate.

### Promotion record

Tier: profile-evidence

Model: Qwen4-35B-A3B IQ8R whole-helper (expert-split 128,128, two gfx1100 ranks TP2 exact, one gfx1201 head helper, p2p off), lane build of main with rad0101 and rad0102 composed.
Mechanics: patch-rebase-check --all 45 clean on Radiance 2.8.0; patch-package tests pass; the native prequeue contract and cancellation host tests pass; the helper compiled with the prequeue on a core carrying rad0102 and typed handoff.prequeue (auto|off) is in main.
Activation: the helper logs native IQ8R prequeue on, lanes 0 and 1 rows 16 entries 1024, static tables 692232 device bytes, only with handoff.prequeue auto and rad0102 composed; with off or a stock core the stock path runs.
Identity: greedy token IDs (temperature 0, three 64-token prompts, a 256-token reply) identical with prequeue off and auto, sequentially and in repeated concurrent batches; identical again after six cancellation rounds (two of four streams closed by the client) under load; helper placement_fault=0 journal_fault=0. See docs/evidence/2026-12-10-rum47-native-prequeue.
A/B: single 256-token request wall rate 158.7 tok/s off against 245.1 tok/s auto on the first run; repeatability and the managed DFlash2 rate are not measured. Not qualified: live placement moves, a second helper, 262K sessions.
