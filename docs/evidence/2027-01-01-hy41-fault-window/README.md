# Hy4.1 four-client GPU faults and expert routing

**Two fixed-placement runs stopped reporting progress at the same
59,392 tokens.** They ran different GPU kernels. Both split the first
1,024 tokens across two requests. All five successful controls started
with a single request. These runs leave the effects of scheduling,
arithmetic and hardware unresolved.

This is an offline comparison of the [original and fixed-placement
failures](../2027-01-01-hy41-recovery/README.md) and the [registered
kernel trials](../2027-01-01-hy41-native-prompt/README.md). No new
device work was run.

## Where progress stopped

The [eight runs](windows.tsv) used four equal, uncached prompts of
32,762 tokens and six output positions per request. The fixed runs
followed eight serial retrieval prompts. The earlier moving-placement
run had a different lead-in.

| Fixed runs | First allocation | Last common progress, seconds | Exact answers |
| --- | --- | --- | --- |
| Original grouped FP16, qualified | 896 + 128 | 29.50 | 0/4 |
| Registered normalized FP16, run-norm14 | 896 + 128 | 31.02 | 0/4 |
| Fallback, base3 and two monitored starts | 1,024 | 79.61–80.63 | 12/12 |
| Registered BF16, scalar then packed | 1,024 | 48.20 and 36.64 | 8/8 |

The two [progress histories](progress.tsv) differ in rounds 1–17.
At round 18 both show 2,048 / 2,048 / 4,096 / 10,240 tokens, sorted
by request length processed. They agree through round 58, ending at
7,168 / 7,168 / 14,336 / 30,720. The five controls continued to
7,296 / 7,296 / 14,464 / 31,360 and completed. Progress is observed
at the client. It cannot identify the exact failing step.

The earlier moving-placement run started at 1,024, passed round 58
and returned one key before it faulted. The initial split therefore
cannot be necessary for all three faults.

## Why the two monitored starts cannot exclude an input-dependent fault

The two fallback traces had the same sorted client progress. Yet the
number of live expert routes on each card varied across corresponding
gate/up operations as soon as concurrent prompts began.

| Window | Calls per XTX | Different counts on rank 1 | Different counts on rank 2 |
| --- | ---: | ---: | ---: |
| Eight serial prompts | 2,624 | 0 | 0 |
| Concurrent rounds 1–17 | 697 | 638 | 642 |
| Concurrent rounds 18–58 | 1,681 | 1,648 | 1,650 |

On rank 2, **2,292 of 2,378** counts differed through concurrent round
58. A difference in live routes is compatible with different requests
getting the long slice. It does not show a wrong answer. Matching
counts would not prove identical expert IDs either. The traces checked
the tables on their own streams and disabled tape replay on the
monitored ranks. Neither captured the failing dispatch.

The [placement samples](samples.tsv) show all routed experts resident
on both XTXs, with no recorded promotions, demotions, streaming or
host-to-device expert bytes in the sampled windows. The last samples
covered 59,392 tokens for qualified and 57,344 for run-norm14.
The R9700 streamed 4,631,261,184 and 4,175,069,184 bytes respectively.
This weakens an explanation based on sustained XTX expert movement.
It leaves the interval after each last sample unobserved.

## What the device reports establish

All [three queues](reports.tsv) reported device 2, the same physical
XTX in these runs. Their ring indices differ. The reported gate/up
[tables](../2027-01-01-hy41-native-prompt/fault-shapes.tsv) differ too.
The runtime's `report_running` in `core/device/aql.cpp` inspects the
packet at the queue read index. It gives no faulting instruction.
Only one fault page was a single address bit away from its table page.

The [compiled code](isa.tsv) confirms FP16 matrix inputs in both
faulting implementations. The third used modified arithmetic in
the registered kernel. Both BF16 variants completed the observed
workload. The instruction mix and register usage also changed.
These results cannot identify an arithmetic bug, a specific card
defect or a damaged pointer as the cause.

## Reproducing the comparison offline

Use the retained inputs under the [manifest](manifest.json) raw root.
The raw logs contain machine addresses and stay local.

1. For each run read `clients-4-equal.progress` under `runs/<run>`.
   Keep timestamped progress records with total 32,762 and cache zero.
   Skip the initial zero reports preceding the first positive count.
   Take the next 58 groups of four in file order. Each group spans
   at most 0.01 s and is separated from the previous one by at least
   0.40 s. Sort the four processed counts independently each round
   and check their sum equals 1,024 times the round number. Use the
   latest time in group 58. Compare each reply with its indexed key
   as in [pool_probe.py](../../../tools/lab/hy41/pool_probe.py).
2. For [routing](routing.tsv), verify matching serial prompt hashes
   in watch5 and watch7. In each engine log select `HYWATCH` lines by
   rank and width 3,072. Align in log order and check that the same
   41 operation IDs repeat, each with 16,384 slots covered in the
   compared window. Count unequal `live` values (offset 172) for the
   first 64 batches of 1,024 serial tokens, then 58 concurrent batches
   and one further batch. The [watcher](https://github.com/audiagentic/bigcherry/blob/84705880d/tools/lab/hy41/pointer_watch.inc)
   emits snapshots after the step drains.
3. In each fixed run's `clients-4-equal/samples.jsonl`, subtract the
   initial rank counters at step 136 from the first sample at or
   after step 194, or the final sample if earlier. Keep the end step
   and instantaneous cache occupancy. The samples are about five
   seconds apart and can overshoot round 58. Rank 0 is repeated for
   comparison alongside each XTX.
4. Take the final owner 2 prompt sample and device 2 queue packet from
   each fault log. Reduce the read index modulo 4,096. Use ROCm LLVM
   to extract `.hip_fatbin` from each retained `moe.hip.o` and unbundle
   the gfx1100 object. With `llvm-objdump --disassemble-symbols`, count
   FP16 and BF16 WMMA sites for the exact symbol in the third report
   across the four registered objects. Read register counts with
   `llvm-readelf -n`. For the old symbol use the two identical retained
   code objects. Counts are static sites, not run-time execution counts.
