# RSC21: the host KV tier turns itself off on tp3-long-q8

Date 2026-11-29, bc-radiance 2030.12.0, `qwen27b-tp3-long-q8` as in `../2026-11-29-rsc21-growing-session-baseline`
(524288, `bf16_i8`, three cards, stock power), `prefix-cache-ttl: 0`.

Purpose: repeat the competing-load probe (where a paused conversation lost its reuse) with the engine's host KV tier.

Test config only: `x-bigcherry.memory.host-kv-mib: 36477`, enough to hold one full GPU KV pool (938,960 tokens on each
of three ranks, from the startup capacity lines) and well under the host memory available before the start. A managed
start takes this key and derives `prefix-cache-mib` from it; a `prefix-cache-mib` written in the file is refused.
Nothing is shipped.

Result: the server starts, then warns

```
W kv tiers: no device gather/scatter for group 1 at a 12544-byte fragment, so a finished conversation cannot leave VRAM. The tiers are off.
```

and runs without a host tier (`startup-lines.txt`). The server stopped cleanly after three probe requests and power
settings were unchanged.

## Cause (from source; not a missing kernel or an unsupported width)

- `core/runtime/tierexec.cpp` resolves `gather_rows` and `scatter_rows` without naming a rank.
- With `rad0016_vtp14_rank_code_selection`, a question for no rank accepts only a device kernel that **every** rank's
  card can run.
- This rig mixes two builds: `libr3` serves ranks 0 and 1 (gfx1100) and `libr4d` serves rank 2 (gfx1201). Both
  release libraries contain `gather_rows_u8` and `scatter_rows_u8` (limit: width a multiple of 4; 12,544 is), but
  neither covers all three ranks, so nothing resolves.
- `rad0016`'s README already lists this under known limits: the tiers fail closed on a mixed rig.

## Possible fix (not made)

Pass each rank's number from `core/engine_bringup.cpp` into `TierExec::configure` and from there into the two
`resolve` calls, as a managed patch that requires `rad0016`. No kernel change is needed. Proof would be: patch tests;
a selection test with two libraries each masked to part of the ranks (no rank resolves nothing, each rank resolves its
own library); then on the cards, the tiers reported on and a conversation moved to host memory and back that reuses
its tokens, compared with a cold run of the same prompt.

Consequences:

- On this config, KV evicted under competing load cannot move to host memory.
- The managed start accepted the requested tier and served without it; only the engine's warning says so.
- The KV pool came out at 937,616 tokens, against 938,960 without the tier requested.

Not tried: a rig with one GPU type, another rank split or model, and any engine change.
