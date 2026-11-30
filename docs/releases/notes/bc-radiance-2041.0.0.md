# bc-radiance-2041.0.0

BigCherry on Radiance `v2.4.1` (upstream `fe12b49a610b`).

## Radiance 2.4.1

BigCherry now builds on upstream Radiance v2.4.1 (previously 2.3.0).

**What changed**
- All managed patches ported to 2.4.1 and the production composition narrowed: the collective timeline and step-phase trace move to the diagnostic build, the shelved n-gram helper component is archived, and the vision tensor-parallel and helper-config patch sets are folded into serving-core. Plugin ABI 47 combines upstream ABI 46 with the retained local layout extensions.
- Upstream 2.4.1 brings the chat-history snapshot point, the dead-prefix sweep, accurate prompt counts across preemptions and new prefill GEMM rows; they are used as upstream ships them.
- Release numbering follows the pin: 2041.x is Radiance 2.4.1.

**Measured against 2031.7.0 (Radiance 2.3.0), efficient power**
- Qwen3.8-27B three-card q8: KLD identical to every digit (mean 0.000836, top-1 97.85%); decode 1 stream, 44K prefill and cold 27K TTFT equal; six-stream aggregate -1.5%, inside the old build's spread.
- Flash-Next four cards: decode and TTFT equal or better; long-document prefill -0.55% (tracked).
- 10-minute long-context stress at 524288 tokens: no faults or stalls.

**Checks**
Canonical lane build, ABI checks on every DSO, component tests, every shipped config explained, CPU smoke, installer pack/restore and rollback.

**Known limitations**
The Flash-Next document prefill gap is small and not yet attributed; the host KV tier stays off by default in this release.
