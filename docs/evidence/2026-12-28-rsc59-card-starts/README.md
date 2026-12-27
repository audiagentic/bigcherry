# RSC59 step 5: the two card starts (27 December 2026)

Build: main `271a2af2c` with the experiment `rsc59-draft-window` (patch `rad0142_draft_window_default`), ROCm 7.2.4.
Both layouts ran as shipped in `layouts/radiance/test`, with only the port changed, on a fresh work root (stock power).
Each start had one long and one short request with a known answer, then a long first turn, one unrelated request and a
second turn on the first conversation.

| | `qwen4-tp2-xtx-iq8r-r9700-helper` | `flashnext-4gpu-bf16i8` |
|---|---|---|
| Left out by the layout | `checkpoint-draft-window` | `memory.host-kv-mib` (and no such drafter) |
| `--checkpoint-draft-window` | `on [auto]`: the block drafter keeps its own window beside linear state | `off [auto]`: no block drafter window that only this option would keep |
| RAM cache | off, as the layout states | `auto`: 15,912 MiB, larger than 12,288 MiB; fits beside the three helpers |
| Host room for the RAM cache | not asked for | about 69,500 MiB after the helpers, the checkpoint slots and the reserve; the engine admitted `--prefix-cache-mib 15912` |
| Drafter window in a slot | 5.12 MiB of 36.73 MiB a slot, rank 0 | none |
| Second turn | 15,296 of 15,362 prompt tokens cached; the engine says a hit needs no draft refill | 15,296 of 15,353 cached |
| Known answers | 1 of 1 long, 1 of 1 short | 1 of 1 long, 1 of 1 short |
| Faults in the engine log | 0 | 0 |

So `flashnext-4gpu-bf16i8` does not need to state 12,288 MiB, and `rad0142` passed the start it needed before promotion.

No speed was compared. The prefix hit shows that the slot restores; it does not show what the refill would have cost.
