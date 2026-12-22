# rad0132_tier_empty_leader

**Status:** validated
**Plan item:** RSC44

## Summary

The host KV tier stays on when the leading rank keeps no KV cache (a layout that splits KV 0,0,1). Before, that rank refused to configure, which turned the tier off for every rank while /metrics still reported its size.

## Outcome

Card-free: the tier round trip passes with empty leading ranks (worlds 2 and 3, plain and fragmented, verify on); the 270 other memory tests are unchanged.
Card: NemoChonk with a 16 GiB tier evicted a 34,304-token prompt and reused 32,768 tokens of it, with the same reply and 2,048 of 2,048 verify checks passed. The shipped NemoChonk config still sets `host-kv-mib: 0`.

## Detail

- A leader with no cache of its own still chooses and reserves the block ids every rank restores into.
- A tier that cannot be set up is named in one warning at start, and /metrics reports 0 for it.
- Parcel and peer-to-peer handoff from such a rank stay refused.
