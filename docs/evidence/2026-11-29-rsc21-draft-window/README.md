# RSC21: `checkpoint-draft-window` on small turns (A/B/B/A)

Date 2026-11-29. `qwen27b-tp3-long-q8` as in `../2026-11-29-rsc21-growing-session-baseline` (524288, stock power), on
bc-radiance 2030.12.0, three cards, one `gpu` lease per arm. A = that config; B = the same plus
`checkpoint-draft-window: true`. The startup log confirms the flag in B.

Client: upstream `agentreplay.py`, `--parents 1 --system 20000 --turn 200,1000 --sub-every 0 --reply 128 --context
100000`: 96 turns, 22K → 100K, median growth 702 tokens including the reply. The turn sizes are the same in every arm;
the text of the replies and the session nonce are not.

Why small turns only: in the 2K-turn baseline every turn appended more than a drafter window (2,048) and
`draft_refills_total` stayed 0, so the flag had nothing to save in that shape. It was not run there.

## Result (turns 2-96)

| | A1 | B1 | B2 | A2 |
|---|---|---|---|---|
| recomputed tokens per turn, median | 2,581 | 852 | 859 | 2,581 |
| recomputed tokens, total | 250,575 | 95,480 | 95,621 | 250,697 |
| first token, median ms | 1,355 | 570 | 583 | 1,374 |
| first token, p90 ms | 1,802 | 974 | 1,009 | 1,798 |
| first token median, 20K-60K / 60K-100K ms | 1,260 / 1,578 | 518 / 694 | 528 / 659 | 1,258 / 1,585 |
| turn wall, median s | 2.28 | 1.41 | 1.39 | 2.17 |
| turn wall, total s | 220.9 | 140.9 | 139.2 | 215.5 |
| decode tok/s, median | 147.3 | 153.2 | 155.9 | 155.4 |
| draft acceptance | 0.837 | 0.902 | 0.927 | 0.932 |
| draft refills | 91 | 0 | 0 | 91 |

With the flag the engine recomputes about what the turn appended, plus about 150 tokens; without it, a drafter window
more and back to a checkpoint. 62% fewer tokens are recomputed, the median first token comes 58% sooner and the 95
turns take about 36% less time. Both pairs agree. Decode speed and draft acceptance show no change larger than the
difference between the two A arms.

`draft_window_stale_ckpt_total`, `prefix_window_seed_failures_total` and preemptions were 0. Every arm stopped cleanly
with power settings unchanged.

## Cost

The slot count stayed at 80 (automatic), and KV capacity was the same in every arm: 938,960 tokens (1.79 sessions of
524288), 12,749,819,904 bytes. A slot grew from 56.11 to 61.15 MiB a rank (5.04 MiB drafter window), about
1.18 GiB more pinned host memory over three ranks.

## Not measured

Whether replies are identical or of equal quality with the flag; contexts above 100K; the full 80-slot store under
competing conversations with the flag; other configs and models. No shipped config is changed here.

## Files

`summary.json` (per-arm results, per-turn rows, the checkpoint-slot log lines), `ab.sh.txt`, `abchain.sh.txt`,
`abcmp.py.txt`. The client wrapper is `../2026-11-29-rsc21-growing-session-baseline/wrap.py.txt`.
