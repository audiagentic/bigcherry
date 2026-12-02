# rad0083_prefix_early_publish

## Summary

Early prefix publication, stage 1. With `--prefix-cache-early-publish` (`models.<id>.prefix-cache-early-publish:
true`; off by default), a request still prefilling indexes its prompt's whole entries up to each checkpoint its step
commits, so a request with the same head adopts them before the first one ends. Until now a prompt was indexed only at
its close or preemption.

## Outcome

Validated on the promotion evidence below.

## Detail

### Promotion record

Tier: profile-evidence

Model: Qwen3.8-27B IQ8R (.rad), qwen27b-tp3-long-q8: TP3 over two RX 7900 XTX and an R9700; the scheduler hook is model-independent.
Mechanics: the patch merged as untested (#2016) with card-free tests (the composed-source scheduler and prefix-cache tests) and builds in the production lane on the promotion PR; with prefix-cache-early-publish unset it is off.
Activation: with models.<id>.prefix-cache-early-publish: true the engine publishes the whole entries of a prompt still prefilling up to each committed checkpoint, and radiance:prefix_cache_early_published_total, ..._early_admissions_total and ..._early_adopted_tokens_total count it. NOT demonstrated on a card.
Identity: not measured on a card; with the flag off the patch changes no behaviour by construction (one flag test in the step hook). NO on-card A/B and no identity run exist for this patch.
A/B: none. Promoted at the owner's direction (2026-12-02) without an on-card run; the owner accepts the risk. Known risk from the patch's own notes: running out of memory while a publisher's entries join the eviction list ends the engine process (early_join is noexcept). The check planned after install is one off against on start pair with staggered same-head arrivals (RSC31 step 3). The measured RAM-tier runs (RSC30) were on a build without this patch.
