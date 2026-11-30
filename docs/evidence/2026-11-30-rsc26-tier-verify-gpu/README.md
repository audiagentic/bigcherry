# RSC26: RAM offload on mixed cards with restore verification (steps 2 and 3)

2026-11-30, 21:44-22:13 AEDT, one `gpu` lease. Three-card Qwen3.8-27B q8 (`qwen27b-tp3-long-q8`: 7900 XTX pair and R9700).
The tier-offload lane build from main f2a4ecddf (rad0076, rad0078, rad0079, rad0080, rad0081). Efficient power from the
host's work root, as applied by bc-serve: gfx1100 `sclk_max_mhz=2500 vddgfx_offset_mv=-125`, gfx1201
`sclk_offset_mhz=-300 vddgfx_offset_mv=-100 power_cap_w=210`. Every arm sets `kv-tier-verify: all` with the tier on.
Arms are diffs against the 2031.5.0 shipped config (`arm-*.diff.txt`); the reasoning-effort map they lack does not
apply to these completions requests. Scripts: `gpu-block.sh.txt`, `stress.*.txt`, `resume.*.txt`. Numbers: `summary.json`.

## Step 2: the load that hung, tier on - clean twice

One continuous decode stream beside back-to-back distinct ~130K-token prompts from the first second, 524,288 context,
host tier 65,536 MiB, stop at the first stall (`arm-stress.diff.txt`).

| Run | Result | Long prompts | Decode tokens |
|---|---|---|---|
| 1 | survived 600.8 s | 8 | 2,316 |
| 2 | survived 600.9 s | 8 | 2,292 |

No queue fault, stall, verification failure or tier shutdown appears in either engine log. The tier was on and copying
(`moved.to_host` counted during run 1). Every prompt is new, so this load restores nothing. It shows the hang is gone with
the tier on at the new efficient setting, which matches the earlier finding (`2026-11-30-r9700-undervolt-hang`) that the
-125 mV R9700 undervolt caused the hang, not the tier.

## Step 3: same build, tier on and off, a conversation pushed out of VRAM and resumed

VRAM pool shrunk as in the short-resume test (`max-model-len: 114688`, `gpu-headroom-mib: 10240`). A 56.7K-token
conversation is resumed once from VRAM (the baseline). Then, from an empty cache: turn 1, two other prompts of about
100K tokens, then turn 2 again. Tier on: host tier 24,576 MiB, verify all (`arm-on.diff.txt`). Tier off: host tier 0
(`arm-off.diff.txt`). Counters are read with `/sessions?fresh=1` (rad0078), 30 s after the return.

| | Tier on | Tier off |
|---|---|---|
| Returning turn, wall time | **3.37 s** | **26.76 s** |
| Tokens reused on return | 56,704 (as from VRAM) | 0 |
| Reply ids equal to the VRAM-resumed reply | yes | no (a cold reply) |
| Restores / blocks promoted | 1 / 3,544 | 0 / 0 |
| `moved.restored_tokens` (rad0080) | 56,704 | 0 |
| `moved.verify_checked` / `verify_failed` (rad0081) | 10,632 / 0 | - |
| Transfer failures, lost rebinds, restore cuts | 0, 0, 0 | 0, 0, 0 |
| Turn 1 (cold, for scale) | 25.8 s | 25.8 s |
| Baseline resume from VRAM | 2.20 s | 1.77 s |

10,632 checks are 3,544 entries on each of three ranks. The return took 1.2 s longer than a resume from VRAM. The
earlier stock-power run without verification took 2.3-2.4 s (`2026-11-30-rsc21-short-resume`). The cost of `verify all`
is therefore at most about 1 s on a 57K-token restore, but power differed between those runs, so it is not separated
here.

## Not shown

One run per arm in step 3; one layout (gfx1100 pair plus gfx1201); no layout with a gfx1030 card (RSC28). Verification
checks the host copy, not the transfer back into the pool; the reply equality is the second signal. Host memory and
copy-out cost while decoding with the tier on, beside the tier off, were not measured.

## Open: ordering concerns found by reading the code, not checked

Found while the hang was thought to involve the tier (static review, 2026-11-30). The hang was later traced to the R9700
undervolt, and none of these was seen to fail, but none was checked either. Line numbers are in the 2.3.0 engine source
with rad0076.

- A restore is reported and rebound before a host-side fence (`core/runtime/tierexec.cpp` 625-641, `core/engine.cpp`
  3059-3077); the compute stream waits on the restore event, so this matters only if that wait cannot be enqueued.
- A restore writes into freshly reserved blocks without a compute-to-transfer fence (`tierexec.cpp` 548-588).
- Follower loan marks (`core/engine_bringup.cpp` 5892-5911).
- `flush_copies` waits inside the scheduler lock (`core/sched/mem_iface.h` 575-590).
- The tier shares the expert mover's maintenance stream and reuses its index buffers (`tierexec.cpp` 261-273, 600-638).

Any fix needs a CPU-only state-transition test first (RSC26).
