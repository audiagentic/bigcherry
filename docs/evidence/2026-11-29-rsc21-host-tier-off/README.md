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

and runs without a host tier (`startup-lines.txt`). In engine v2.3.0 the tier needs the `gather_rows` and
`scatter_rows` device kernels at each paged group's per-layer fragment width (`core/runtime/tierexec.cpp`); none
resolved at 12,544 bytes. Which kernel limit refuses that width was not established. The probe was stopped after three
requests, since the rest would only repeat the run without a tier. The server stopped cleanly and power settings were
unchanged.

Consequences:

- On this config, KV evicted under competing load cannot move to host memory.
- The managed start accepted the requested tier and served without it; only the engine's warning says so.
- The KV pool came out at 937,616 tokens, against 938,960 without the tier requested.

Not tried: another KV cache type, rank split or model, and any engine change.
