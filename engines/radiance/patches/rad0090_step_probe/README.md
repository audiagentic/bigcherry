# rad0090 — level-1 step probe (RSC30)

## Summary
Experimental asynchronous per-rank step-end hash recorder for explicit persistent buffers.

## Outcome
Untested; available only in the tier-offload experiment, never enabled by default.

## Detail

Lab-only observational managed Radiance enhancement, **disabled by default**. Only `experiment.tier-offload` selects this patch; no production patch set does. The selected model's native YAML accepts:

```yaml
models:
  example:
    step-probe: "buffers=h,logits;rows=1;bytes=8192;ranks=all;steps=log"
```

The exact native `--step-probe` syntax is `buffers=NAME[,NAME];rows=POSITIVE;bytes=POSITIVE;ranks=all;steps=log`. All five fields are mandatory in that order. Names use ASCII letters, digits, underscores and dots. An unknown/duplicate key or name, unknown rank mode, zero, negative, overflow, invalid character or malformed separator is refused. Absent key means **off**; the option cannot be supplied empty. The selected `bytes` is the maximum copied per buffer *per rank*; `rows` is a maximum of the first rows, clamped to the declared buffer size, with no fixed hidden sample limit.

At model startup each name resolves uniquely on **every rank** using the declared `Program::buffers` table. Both `decl.kind == RAD_BUF_PERSIST` and `decl.domain == RAD_DOMAIN_DEVICE` are required. Undeclared, ambiguous, host-only, derived, transient and weight names stop startup instead of silently probing overlapping activation-arena storage. `RAD_BUF_PERSIST` has a non-shared planned allocation; `RAD_BUF_TRANSIENT` can alias memory shared by unrelated tensors and therefore is unsafe to read after the pass. If `logits` is transient on a model, the operator must choose a truly persistent buffer instead.

On each step, for each selected buffer and rank, an asynchronous D2H copy to pinned host memory and a host-wait event are placed on that rank's compute stream **after the trunk pass but before** a drafter or `issue_ahead` queues the next step. The existing step collection wait precedes hashing; no `rad_stream_sync` is added inside the step. A host event wait ensures other ranks' copies have completed. The engine emits one Info-level `probe-step` identity line and an Info-level sample for every rank/buffer, for example:

```text
probe-step step=7 phase=decode n_seq=1 n_tok=1 seqs=[2:1:100]
probe step=7 phase=decode n_seq=1 n_tok=1 seqs=[2:1:100] rank=2 buf=h dtype=bf16 rows=1 n=4096 hash=00000000000000f0
```

The hash is 64-bit FNV-1a over the sampled **bytes**; `n` is elements determined by dtype. First-rows-only hashes cannot identify the first faulty layer or operator and may miss errors outside selected rows or buffers. Align two runs on step phase and sequence identity, not global step counter alone; after first divergence, generated continuations can differ.

**Cost**: when disabled, only predictable checks of an empty native string in the existing path; no pinned buffers/events/copies, extra synchronization or log output. When enabled, bring-up reserves per-rank pinned host slots and events, and each step adds one bounded D2H copy/event record/event wait, host hashing of at most the selected byte budget and one Info log per selected buffer on every rank. Runtime timing impact is not yet measured: even an async copy can perturb concurrency and a host event wait may stall on a slower rank. Compare stock-vs-stock for reproducibility and rerun an untraced power-point comparison to verify the diagnostic has not hidden the fault.

**Level 2 remains unimplemented**: add architecture-specific (gfx1100/gfx1201) device hash kernels, program-builder per-op injection hooks and a per-rank device results ring, then copy that ring once at step end to locate first divergent layer, operation and rank. It requires separate GPU qualification.

Card-free validation: native configuration parser and formatter tests, patch-catalog/docs tests, tier-offload-only compose and syntax build. The patch has no environment-variable input or production activation.
