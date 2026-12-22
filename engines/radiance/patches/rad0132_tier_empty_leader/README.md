# rad0132_tier_empty_leader

## Summary

The host KV tier stays on when the leading rank keeps no KV cache (a layout that splits KV 0,0,1). Before, that rank refused to configure, which turned the tier off for every rank while /metrics still reported its size.

## Outcome

Validated on the promotion evidence below.

## Detail

The host KV tier with a leading rank that keeps no KV cache. See [SUMMARY.md](SUMMARY.md).

### Promotion record

Tier: profile-evidence

Model: NemoChonk Nano 95B-A7B IQ8R TP3 (two XTX plus R9700; kv=0,0,1, so the leading rank keeps no KV cache), bf16 KV, with host-kv-mib 16384.
Mechanics: Applies to the 2.12 release chain; the card-free tier round trip with empty leading ranks passed at worlds 2 and 3 with verify on. Built and served as experiment tier-empty-leader (77a49e2b7).
Activation: The host tier starts on (16.00 GiB, 103204 entries) with this layout, where the engine otherwise reports it off. The change acts only when the leading rank keeps no KV cache; the shipped NemoChonk config still sets host-kv-mib 0.
Identity: A 34304-token prompt evicted to the host by four 64005-token prompts and sent again reused 32768 tokens, restored 2048 blocks and gave the same 82 reply tokens; with kv-tier-verify all, 2048 checked and 0 failed.
A/B: One run each, no throughput comparison: the returned prompt took 1.07 s (1.17 s with verify) against 13.78 s (13.53 s) cold, with no transfer failures. Layouts whose leading rank holds a cache: the engine memory suite passes the same 270 tests with and without the patch.
