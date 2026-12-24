# NemoChonk Nano 95B-A7B bring-up, 2026-12-21

[Plan](../../planning/active/run-nemochonk-tp3/README.md) · [Design](../../design/nemochonk-nano-tp3-attention-rank.md)

## NCK02 single R9700

Radiance 2.11.0, installed release 2110.3.0, build d10ea67bb26b906ec1dff7f56722bae7.
Use the [model registry](../../../config/models.toml) for byte counts, SHA256 and upstream revisions.
Both conversions use IQ8R and packed MXFP4 experts. The corrected
[conversion](https://huggingface.co/1337Hero/nemochonk-nano-native-radiance/tree/a917529abc0e5ae385d600b3dcab8bd0980ad584)
was downloaded and verified, then distinguished locally by the -head suffix.
Its INT8 output, GDP grouping and compatible draft projections all changed.
The earlier file fails with three speculative tokens at mtp.blk.72.attn_qkv.weight.

Use bc-serve explain then serve with the matching [candidate](../../../engines/radiance/configs/candidates/)
via --native-config and its --model-root. Run under the exclusive gpu lease after inspecting
VRAM and processes. Run tools/lab/radiance/nck02_control.py PORT against the loopback owner.
Each sample uses the first one or four Gate E real prompts, 256 generated tokens per request,
temperature zero and ignore_eos. Wall throughput includes prompt time and reasoning tokens.
One sample per cell cannot resolve a small difference or isolate head precision.

| Conversion | MTP | BF16 KV GiB | Pooled tokens | One client tok/s | Four aggregate tok/s | Cold 8,190 / 32,766 tokens to first output (s) |
|---|---:|---:|---:|---:|---:|---:|
| [Earlier BF16 head](bf16head.jsonl) | 0 | 9.14 | 1,048,640 | 25.19 | 70.24 | 14.438 / 58.729 |
| [Corrected INT8 head](i8head.jsonl) | 3 | 10.37 | 1,048,592 | 27.07 | 61.23 | 14.736 / 59.447 |

Four slots of 262,144 share the pool. Single-session 1M admission is covered below. Full 1M generation remains untested. The corrected run
placed 17.49 GiB of weights in VRAM and 37.65 GiB in host memory, including 33.04 GiB of routed
weights accessed across PCIe. Prioritize expert residency. The 49,888 MiB host pool reservation
is a starting point for the placement sweep.

The earlier build completed a cold 131,070-token input in 241.918 s and retrieved three codes
at 10/50/90% depth in separate ~12.9K prompts. At 262,142 tokens it failed after ~509 s with
HTTP 500 and "mistrallarge5 sdsa: block table pitch mismatch or exceeds max_ctx".
The opt-in nck02-pitch experiment includes the scheduler's spare page in sparse scratch sizing.
Reproduce the boundary with --lengths 8192 262144.

## NCK04 cache quality

[Full vocabulary comparison](fp8.json) on the corrected model, rad-kld-corpus-4.jsonl,
four documents, 7,104 positions, one 8,192 slot and MTP off. Native FP8 relative to BF16
gave mean KL 0.006761, p99.9 0.120346, top-1 agreement 96.06% and PPL ratio 1.001163.
The first three miss the proposed 0.003, 0.08 and 97% gates. Keep BF16 for reference.
Test BF16 keys and INT8 values separately, including retrieval and long-context drift.

## NCK03 XTX expert scale diagnostic

Build tools/lab/radiance/nck03_mxfp4.hip with hipcc -O2 --offload-arch=gfx1100,
include abi and libr3d from the pinned source, compile libr3d/r3d_moe_gemm_mxfp4a8.hip
alongside it and link the matching libref and libr4d. Compare stock with experiment nck03-mxfp4
on one leased XTX. Synthetic top-10 up/down shapes exercise M=1,4,16 and activation
groups 32/128. The [patched results](gfx1100-patched.txt) still fail strict BF16 bit
equality with libref, worst relative L2 0.000117. Keep the experiment isolated.

## NCK03 packed integer decode probe

Compile nck03_dot4.hip (deleted in #3660; last in commit 2494a627e^,
tools/lab/radiance/) with hipcc -O3
-std=c++17, the pinned abi include directory and --offload-arch for gfx1030, gfx1100
and gfx1201. Under the gpu lease pass the corrected RAD path, offset 2918436864
and HIP device number. Recheck the offset in rad-info before changing files.
Use ten consecutive block 5 up/down expert pairs, synthetic BF16 normal inputs for
up and squared positive normal for down. INT8 uses amax/127 per 32, E4M3 uses
power-of-two ceil of amax/448. Compute each output reference with double sums.

Each wave computes one output. Decode E2M1 nibbles into signed doubled values in
registers, dot with INT8, then scale each 32-element partial by half the weight
scale times the activation scale. Peak absolute integer partial is 48,768.
Weight payload remains 17 bytes per 32 values versus 33 for expanded codes with
the same scale. Compare packed and expanded initially in ABBA order, ten warmups and 200
timed launches per pass. Repeated data can be cache resident. Timings exclude
activation conversion, routing, transfers and the rest of the model.

[Stock diagnostics](gfx1100-stock.txt) at group 32 show 0.419/0.216 relative L2
for M=1 up/down. The patched values are 0.000103/0.00000990. Group 128 is a
compatibility control. Exact mismatch counts remain visible and the strict checker
returns 1 on differences.

### First projection measurements

[Raw trials](projections.txt), microseconds per ten-expert projection, means of two passes.
Use nck03_mxfp4 with the same RAD path and offset for the E4M3 controls. Select each
leased card at logical device 0. XTX uses the scale-corrected general grouped kernel.
R9700 uses the release libr4d entry point. Both use even/odd expert tables, sorted
routing and BF16 output. DOT4 assumes fixed contiguous routing and FP32 output.
These differences and the specialized mapping confound any attribution to arithmetic alone.

| Card | Packed DOT4 up / down | Expanded DOT4 up / down | Grouped E4M3 up / down |
|---|---:|---:|---:|
| XTX 0 | 33.71 / 24.44 | 17.01 / 22.05 | 449.59 / 2378.72 |
| XTX 1 | 33.23 / 24.83 | 17.09 / 22.39 | 441.88 / 2332.10 |
| R9700 | 30.14 / 18.09 | 24.30 / 20.55 | 25.55 / 24.45 |
| 6900 XT | 32.94 / 29.04 | 29.55 / 49.56 | unmeasured |

The first XTX packed pass was much slower than the second. Treat these as screening
data. All four devices passed the DOT4 software reference check (relative L2 at most
7.42e-8 normalized by the BF16-input output norm). With identical packed weights,
the INT8 input change alone gave 0.520% / 0.505% relative output L2 against BF16.
E4M3 gave 2.77% / 2.09%. These synthetic vectors cannot establish generation quality.
The native checks returned success from both APIs but had up to five differing BF16
values per projection versus libref.

Prioritize a routed, small-M XTX kernel with INT8 produced directly from the original
activations. Avoid rounding FP8 a second time. Compare with an equally specialized
E4M3 implementation, include packing and scatter, then check logits and serving speed.
Keep R9700 FP8 as the baseline and test the 6900 XT including helper transfer costs.

### Matched projection layout and larger working set

[Rotating trials](rotating.txt) use the fourth argument 16 to cycle over 160 real
experts (255 MiB per projection packed). Each launch still reads ten experts.
Compare packed DOT4, expanded DOT4 and packed weights with E4M3 activations
in ABCCBA order. The third variant unpacks pairs into half fields and uses
FP32-accumulating half dot products, compensating for the two exponent biases.
This isolates the layout effect and keeps the same FP32 output and wave allocation.
It differs from R9700's production WMMA path. Numerical checks use the first set
after each trial. All four devices passed. Means in microseconds follow.

| Card | Packed DOT4 up / down | Expanded DOT4 up / down | Packed E4M3 via half up / down |
|---|---:|---:|---:|
| XTX 0 | 28.36 / 37.25 | 40.45 / 49.35 | 31.32 / 32.60 |
| XTX 1 | 27.84 / 36.39 | 40.61 / 49.40 | 31.77 / 33.14 |
| R9700 | 34.23 / 33.71 | 73.55 / 54.53 | 39.52 / 31.99 |
| 6900 XT | 48.92 / 68.95 | 77.18 / 143.47 | 47.99 / 66.64 |

Keep weights packed. The matched comparison removes most of the apparent XTX
advantage over grouped E4M3. The between-pass variation on DOT4 exceeds the gap
between the packed implementations on the XTX pair. Retain both candidates until
a randomized, warmed routed test with real activation packing and output quality checks.

## NCK02 sparse boundary retry

An isolated development engine (build 51709362133f3aff8df3ca6bc2f6e5ab, SHA256
d8c4f1f52b2f2e70623b706dd82b8575ed33fc026166bdcfa7a44a1e7591ff85) with the
nck02-pitch mistrallarge5 plugin (SHA256
f2c9a84cc49a2f829cdecada958b0b8db214c9efe28522ba602d476d45b8af8d) ran the
corrected model with MTP 3 and BF16 KV. The [retry](pitch.jsonl) accepted
262,142 cold input tokens and produced one token after 495.662 s.
Model revision, engine and draft settings also differ from the original failure.
Treat this as boundary coverage. Retrieval, sustained decode and exact full-length
behavior still need separate checks. The installed release was left unchanged.

### Reservation sweep on the same isolated engine

Change only max-model-len and max-num-seqs for each arm, using distinct loopback
ports. Use --lengths 8192 for the additional arms. Each starts with a fresh owner.
Weights are initial placement. Route misses per step were unavailable in metrics.

| Slots × limit | KV GiB | VRAM weights GiB | Routed host GiB | One client tok/s | Four clients tok/s | Cold 8,190 s |
|---|---:|---:|---:|---:|---:|---:|
| [4 × 65,536](65536.jsonl) | 2.75 | 25.63 | 24.89 | 27.22 | 59.18 | 14.031 |
| [4 × 131,072](131072.jsonl) | 5.29 | 22.92 | 27.61 | 27.45 | 63.23 | 14.361 |
| [4 × 262,144](pitch.jsonl) | 10.37 | 17.49 | 33.04 | 26.99 | 63.04 | 14.753 |
| [1 × 1,048,576](1048576.jsonl) | 10.21 | 17.66 | 32.87 | 23.00 | 49.25 queued | 14.757 |

Four clients queue through the single slot. The [1M candidate](../../../engines/radiance/configs/candidates/nemochonk-r9700-1m.yaml)
allocated 1,048,656 tokens and ran short prompts only. Keep four 262K slots as
the throughput control. There is no clear benefit from halving this reservation
in the short samples. Repeat with sustained loads before selecting a default.
