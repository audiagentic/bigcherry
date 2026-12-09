# Radiance implementation notes

## Fixed-depth Flash-Next scheduler and replay authority (RUM08)

For the released `flashnext-4gpu` profile the single effective step-timing
authority is the upstream Radiance scheduler, with explicitly selected
`prefill-interleave: 0` and `mixed-step-target-ms: 0`. It runs fixed-depth
MTP (`num-speculative-tokens: 3`). Admission uses the default **arrival**
order; there is no active `prefill-governor` override or second adaptive
interleave/depth controller in this profile. `rad0036` remains composed as
an independently useful **optional long-prefill admission** policy, but
its budget/age/remaining modes are not active for `flashnext-4gpu`.
The archived `rad0013` and `rad0047` are not composed: upstream
`Qwen4exp::pass_key`, `Ctx::pass_key` and the keyed-context issue path
own fixed-shape decode/verify/MTP replay.

The long-Qwen profiles explicitly choose `rad0036` budget/age admission
and `prefill-interleave: 2` for *separate* decode/prefill timing. This
does not constitute two admission owners, and their long-profile behavior
is not qualified by the Flash-Next fixed-depth replay check. New adaptive,
suffix and traversal proposals are outside this profile.

See [RUM08 completion evidence](../../../evidence/2026-11-22-rum08-completion/README.md)
for the upstream key/boundary tests, installed-release hardware trace
and any remaining acceptance gaps. HIP phase traces observe pass kinds
and timings, not replay hashes or actual `RadArgs`; evidence must not
claim argument equality from trace rows alone.

## Archived patches

Retired patches are kept unchanged as evidence under [engines/radiance/patches/archive](../../../../engines/radiance/patches/archive/ARCHIVE.md) (reason, successor and evidence per patch in ARCHIVE.md); they are never built or composed.

| Package | What it was for | Final state |
|---|---|---|
| [rad0001_drain_mover_before_arena_free](../../../../engines/radiance/patches/archive/rad0001_drain_mover_before_arena_free/SUMMARY.md) | Drain GPU transfers before freeing memory | `superseded` |
| [rad0003_mtp_full_head_switch](../../../../engines/radiance/patches/archive/rad0003_mtp_full_head_switch/SUMMARY.md) | Optionally draft with the full model head | `rejected` |
| [rad0006_heat_freeze_diagnostic](../../../../engines/radiance/patches/archive/rad0006_heat_freeze_diagnostic/SUMMARY.md) | Freeze expert movement for diagnosis | `superseded` |
| [rad0007_hc_pf2_fp8_down](../../../../engines/radiance/patches/archive/rad0007_hc_pf2_fp8_down/SUMMARY.md) | Unused experimental FP8 HyperConn kernels | `rejected` |
| [rad0034_prefill_concurrency](../../../../engines/radiance/patches/archive/rad0034_prefill_concurrency/SUMMARY.md) | Earlier long-prefill concurrency limit | `superseded` |
| [rad0035_prefill_order](../../../../engines/radiance/patches/archive/rad0035_prefill_order/SUMMARY.md) | Earlier prefill ordering and ageing controls | `superseded` |
| [rad0039_moe_heat_observer](../../../../engines/radiance/patches/archive/rad0039_moe_heat_observer/SUMMARY.md) | Observe expert usage without changing placement; inactive | `untested` |

Retired n-gram GPU gather: [archived source, experiment and re-entry notes](../../../../tools/lab/radiance/archive/ngram-helper/RETIREMENT.md). Native n-gram placement remains supported.

## Historical v2.3.0 long-context experiment (three-card Qwen3.8-27B q8)

What was measured on engine v2.3.0 with a copy of `qwen27b-tp3-long-q8` raised to `max-model-len: 524288`. That release's shipped config stayed at 262144; the longer context was a test override. Each case was run once or a few times and is not a guarantee. Positions past 262144 are outside the model's training context and answer quality there was not measured.

- **Reuse while it grows.** From 22K to 520K tokens in 164 turns, no turn re-read the whole history and 98.7% of prompt tokens came from the cache. A turn recomputes the new text, the whole previous reply and a little more. The wait for the first token grows with length (median about 1.5 s below 64K, 4.5 s near 512K) because each recomputed token costs more ([evidence](../../../evidence/2026-11-29-rsc21-growing-session-baseline/)).
- **Pauses.** `prefix-cache-ttl` defaults to 3600 s and the config does not set it. A conversation paused longer than that loses its reuse and the next turn re-reads everything (shown with a 60 s setting). `0` turns expiry off (still reused after a 90 s pause). A real overnight pause was not run: the owner replaced it with short-timer simulations (`docs/evidence/2026-11-30-rsc21-short-resume`). A conversation pushed out of VRAM by other long prompts is recomputed in full on the v2.3.0 setup under test, which had the host tier off.
- **Other long requests.** Expiry off does not reserve anything for a paused conversation. The cache holds about 939K tokens, fewer than two conversations of 524288. After ten other prompts of 106K-235K tokens, a paused 72K conversation reused nothing (33 s to its first token); its following turn reused again (same evidence).
- **While another reply is being written.** In one run with nine prompts of 106K-136K tokens arriving beside a reply, that reply slowed from about 142 to about 12 tokens/s while they were read, with gaps of up to 1.7 s; each long prompt took about 69 s ([evidence](../../../evidence/2026-11-30-rsc21-tier-restore/), run B).
- **Small turns.** In the original baseline, turns that added fewer than about 2K tokens recomputed 2K-5K because the draft model's window was refilled. That baseline did not enable `checkpoint-draft-window`; the shipped 27B TP3 Q8 and long-context Q8 configs in `bc-radiance-2070.0.0` enable it ([evidence](../../../evidence/2026-11-29-rsc21-draft-window/)).
- **Host-memory KV tier.** The v2.3.0 run used the tier off by default. At the time, the tier-on patch was experimental: one run with the tier on beside a decoding request hung the GPUs and the cause is open. Do not rely on it.
