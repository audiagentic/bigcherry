# bc-iqr vocabulary head: blocks of padding rows are not decoded

2026-11-29, gfx1100 (7900 XTX) and gfx1201 (R9700), stock power, against the shipped libbciqr of bc-radiance-2030.6.0.
Numbers: `summary.json`.

## What was computed for nothing

A vocabulary head cut for uneven rank shares pads each width class's slice with rows whose id is -1. Our three-rank
6-bit head stores 110592 rows a rank for 82816 ids (82688 on the last rank), so a quarter of its rows are padding, and
the tile kernel decoded them. Upstream's two-rank 6-bit and 4-bit heads have no padding.

## Change

Each 128-row tile block first checks its own rows' ids on the device, with the test the store already applies
(`(uint32_t)(id - vocab_offset) < n_vocab`), and returns before reading a code when none passes. No row count is kept on
the host, no id table is read back to the host at launch, and nothing assumes the padding is a suffix: a mixed block is
decoded whole, and a block of padding is skipped wherever it lies. Stored row counts, plane offsets and the gather's
`rank * rc` are unchanged.

## Padding ids' outputs

A padding row has no vocabulary id, so it has no column in the logits. Before, its products were computed and dropped:
the direct store discards the row, and above 32 positions they went to staging rows that the gather never reads, because
it reads only the rows `vrow` names for real ids. After, those products are not computed and their staging rows are left
unwritten. The unit case checks that every logit is written and nothing past the output is.

## Equality

`unit_harness.py` overlay `iqr_vocab_parts`: seven real rank partitions (ours at three ranks, upstream 6-bit and 4-bit at
two) at M 1, 2, 3, 4 and 16, and the built-in heads. 44 output hashes equal on each architecture, selftest failures 0
and 0, the plain-bf16 layout refusal equal, and the f64 check at M 4 passes. Of the six vocabulary kernel records, four
change (register and spill counts; private segment smaller except one gfx1201 kernel, 616 to 648 bytes) and two are
identical.

## Time (cold median of 31, M 1 to 16)

| head | 7900 XTX | R9700 |
|---|---|---|
| ours, rank 0 | -12 to -18% | -15% |
| ours, rank 1 | -16 to -21% | -22 to -23% |
| ours, rank 2 | -16 to -19% | -17 to -18% |
| upstream, no padding (two heads of two ranks) | within 2% | within 0.4% |

On our head a three-rank step waits for the slowest rank. At M 1 that rank went from 937 to 809 us on the XTX (-14%) and
from 769 to 653 us on the R9700 (-15%). These are single-card times of the head alone, not an end-to-end step.

## Cost of the check

`--perfvocab` builds heads with no padding, so it shows only the added work (median of five alternating runs):

| shape | 7900 XTX | R9700 |
|---|---|---|
| K 5120, 82688 to 110592 rows, 6-bit and mixed widths, M 1, 4, 16 | -0.4 to +0.8% | -0.0 to +0.8% |
| K 512, 1792 rows, M 1, 4, 16 | +1.4 to +1.7% (0.5 us) | +3.0 to +3.8% (0.6 us) |

The harness's R9700 verdict is `nonpass` because two built-in K 512 cases read 4.05% and 4.17% slower, just over its 4%
line: that is this fixed cost on a head of 14 blocks. No model has a vocabulary head that small. The XTX verdict is
`checks_passed`.

To run `--perfvocab` against a base plugin without the comparison heads (the release's gfx1100 base), the harness's
selftest edit now prints -1 for an absent comparison and times the vocabulary head.
