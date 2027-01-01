# Hy4.1 grouped prompt kernel withdrawn

ENG39, ENG37 and HY01. The private locked build at `6e4b155fb` passed
eight serial key checks. During the first concurrent test, logical
device 2 (the second RX 7900 XTX) reported a page-not-present fault
while its queue was running `xtx_prompt`. The engine exited with code
70. Do not launch any prefix containing this experimental kernel.

## What changed since the first fault

The [earlier incident](../2026-12-31-hy41-parity/README.md) used
movable XTX experts. On 1 January the native launcher admitted the
fixed configuration with 5,453 local experts per XTX, 1,599 cold
copies from each XTX and 3,280 hot experts pinned on the R9700.
The RX 6900 XT ran the integrated cold bank. The single shared
1,048,576-position INT8 cache, 4 GiB host overlap budget, RAM Engram,
stock power and disabled speculation matched the locked control.

The runtime inventory, bad-layout and wrong-model refusals passed.
All three owner checks passed prompt gather, spill, inverse and
1,000 changing pressure batches each. These checks exercise the
cold bank separately from the XTX prompt kernel.

The [serial comparison](serial.tsv) used identical request hashes to
the earlier bank control. Each prompt had 8,192 tokens, zero cached,
and room for 16 output tokens. Both phrasings of each key matched.
Next, `pool_probe.py --clients 4 --total 131072` submitted four
distinct prompts of 32,762 tokens with room for six output tokens
each. The last pool sample showed 59,392 tokens occupied. All four
responses ended empty. No throughput or full-cache measurement can
be inferred from that run.

## Offline diagnosis

Both reports named the same kernel on the same logical device. The
new fault page was one bit (bit 41) away from a page within the
device's weight pointer tables. The previous fault address was
different. The fault report identifies a page and a queue packet.
It does not identify the failing instruction, the accessed operand
or a defective card.

The compiled gfx1100 code selects the even or odd pair of table
bases, then loads two 64-bit pointers. For expert IDs 0 through
171 the byte offset is `(id * 4) & 0xfff8`, at most 680 for an
86-entry table. This fits the table. It does not establish that every
pointer was valid at use. The root cause remains open.

The [lab builder](../../../tools/lab/hy41/README.md#locked-four-device-target-eng39)
now rejects the grouped option. Larger prompts use the existing
Radiance W4A8 implementation. Preserve the exact-copy checks and
repeat all measurements before qualification.

The clean fallback build passed the native packing check and verified
all 129 runtime hashes. The gfx1100 symbol table contains `direct`
and no `xtx_prompt`. The old object contained both. Five runtime
files differ in the rebuild, so this is not a single-binary A/B
comparison. This record covers only offline checks for the fallback.

The [manifest](manifest.json) records SHA-256 hashes of the raw
observations and runtime inventories. The two inventory files hold
the individual runtime hashes. Check the compact files with
`sha256sum -c SHA256SUMS` in this directory.
