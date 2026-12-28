# HL02 — mapped host attributes and primary GPU read/write contention

**Owner:** HL02. This is a hardware-only laboratory experiment, not a production
receive method, benchmarking framework, or GPU-to-GPU transport implementation.
It reuses the existing `rad50-tester` for its CPU BAR-push control.

## Question

On a host where reads issued by the GPU on the first PEG half halve other
CPU-attached GPUs' host reads **and writes**:

1. Do HIP mapped-host allocations declared `coherent`, `noncoherent` or
   `writecombined` change the **contended** bandwidth, rather than just idle
   throughput?
2. Is the trigger a primary-GPU host **read** rather than a host write?
3. Does the already-verified RAD50 CPU-DMA-BUF push bypass the slowdown in a
   **serial 4 MiB synthetic** producer/consumer protocol while the primary GPU
   reads?

**Limit:** HIP host-allocation flags do not prove the outgoing PCIe No-Snoop
attribute. The first gate is evidence about these HIP allocation modes only.
This tester does not measure three concurrent CPU-to-GPU BAR streams, a host
reduction, a full 10 MiB all-reduce or inference latency.

## Input and build

- HIP/ROCm with gfx1100 and gfx1201 support.
- One isolated writable worktree and build output under the project work root.
- The existing, separately validated `rad50-tester` from RAD50 for the serial
  compare. The result records that executable's checksum.
- **Exclusive GPU lease**, acquired by the caller before every measurement;
  verify no foreign KFD processes. Never kill or signal foreign processes.

Scratch binaries live under `${BC_WORK_ROOT}/tmp/hl02/` (not `builds/`, which holds only content-addressed builds); `rad50-tester` is built from the archived `archive/exp-rad42-cpu-bar-push` tag.

```sh
mkdir -p "${BC_WORK_ROOT}/tmp/hl02"
hipcc -O2 --offload-arch=gfx1100 --offload-arch=gfx1201 \
  tools/lab/radiance/hl02-host-attributes/host_attributes.hip \
  -o "${BC_WORK_ROOT}/tmp/hl02/host_attributes"

# With separately held GPU lease:
# Per-device/transfer matched idle, primary-read and primary-write controls:
python3 tools/lab/radiance/hl02-host-attributes/run_matrix.py \
  --binary "${BC_WORK_ROOT}/tmp/hl02/host_attributes" \
  --output "artifacts/HL02-matrix/xtx-read.jsonl" \
  --primary 0 --victims 1 --directions read --rounds 1 --seconds 0.6 --mib 64

# Serial 4 MiB CPU push vs GPU pull:
python3 tools/lab/radiance/hl02-host-attributes/run_push_control.py \
  --reader-binary "${BC_WORK_ROOT}/tmp/hl02/host_attributes" \
  --rad50-binary "${BC_WORK_ROOT}/tmp/hl02/rad50-tester" \
  --output "artifacts/HL02-matrix/push-xtx.jsonl" \
  --primary 0 --victim 1 --iterations 10
```

CLI ordinals are from the **run's observed topology**, not model or engine
constants. `--reverse` reverses the order of host-memory attributes or
load-control arms, respectively. Three complete sessions with alternating
order were used for the 2026-11-13 evidence. Each primary-background process
is a direct child of the runner, which terminates **only its own process** and
captures its completed bandwidth.

The C++ probe initializes and verifies all GPU-readable words on the GPU
before/after each workload; the write path checks the final pattern. A
per-condition event timer separately counts device-time and wall-time GB/s.
Results are only eligible when every condition is a complete, zero-error
record. The serial RAD50 comparison has independent GPU full-word checks.

## Output, safety and disposition

Original JSONL files are generated in ignored, run-scoped `artifacts/`
folders. Normalized per-sample CSVs and the analysis are retained in
`docs/evidence/2026-11-13-hl02-transfer-matrix/`; they omit host absolute paths
and physical BDF identity, retaining topology roles and command parameters.

The default GPU pull remains the reference and fallback. No production engine,
tooling package or runtime layout is changed. The documented negative result
on HIP non-coherent flags does **not** authorize PCI configuration writes.

Next gates: actual PCIe transaction attributes if actionable, primary duty
cycle, sustained three-destination CPU pushes simultaneous with GPU partial
writes, 10 MiB GPU-live R9700 and XTX fault/lifetime correctness, and an exact
TP3 CPU sum evaluated against the improved VTP36 GPU candidate.

## 2026-11-14 follow-up: GPU-live generation and 30-iteration repeats

Two bounded runners extend the original RAD50 proof without changing its
existing CPU/GPU code. They require an independently acquired exclusive GPU
lease and a no-foreign-KFD preflight:

- `run_live_repeats.py --binary <rad50-tester> --output-dir
  artifacts/HL02-live-idle --devices 0 1 2 --iterations 100 --rows 768`
  runs the unchanged RAD50 `dmabuf-live-parallel` pre-armed GPU consumer
  on each destination separately. It validates complete/verified counts,
  0-status and tester exit, emits a digest of the exact binary, and retains
  stdout/stderr and a machine-readable JSON summary.
- `run_live_under_read.py --reader-binary <host_attributes> --rad50-binary
  <rad50-tester> --output-dir artifacts/HL02-live-contended
  --primary 0 --victims 1 2 --iterations 100` repeats the same test on
  each victim while an independently running primary GPU actively reads
  64 MiB of mapped host memory. The wrapper verifies source read rate,
  owns and terminates only its child reader, and retains the background
  and GPU verifier outputs. It does **not** push to both receivers
  concurrently.
- `run_push_control.py` with `--iterations 30` is the longer unchanged
  RAD50 4 MiB **serial** direct pull-versus-CPU-push comparison, under
  idle, primary reads and primary writes.

Normalized results and provenance:
`docs/evidence/2026-11-14-hl02-live-verification/README.md`.
The original 4 MiB/768-row test is still below the planned 10 MiB TP3
message, and 100 finite serial generations do not replace crash/restart,
ring-wrap, three-way concurrency or exact production arithmetic tests.

## Gate B: concurrent CPU push versus GPU pull (`threeway_push.hip`)

Every visible card receives the same message at once, by GPU pull from mapped host memory or by a CPU thread writing
its GPU-local DMA-BUF; arms mix the two, optionally beside device-time-bounded GPU producers, plus a CPU three-partial
BF16 sum. Every received word is verified on the GPU. Loop kernels stop on a device-time bound as well as the host flag:
an unbounded one hung once and its kill left a card unable to reset until a host reboot.

```sh
hipcc -O2 -mavx2 --offload-arch=gfx1100 --offload-arch=gfx1201 \
  tools/lab/radiance/hl02-host-attributes/threeway_push.hip \
  -o "${BC_WORK_ROOT}/builds/hl02-attributes/threeway_push" -lpthread -lhsa-runtime64
agent-lease acquire gpu --ttl 1h --purpose "HL02 Gate B" -- \
  tools/lab/radiance/hl02-host-attributes/run_threeway.sh "${BC_WORK_ROOT}/builds/hl02-attributes/threeway_push" OUTDIR
python3 tools/lab/radiance/hl02-host-attributes/analyse_threeway.py OUTDIR/session{1,2,3}.jsonl
```

`--push-one` and `--push-pair` take HIP ordinals of the run's observed topology, not engine constants.
Evidence: `docs/evidence/2026-11-14-hl02-gate-b/README.md`.

## T1: the two-shot's byte pattern, pull against push (`twoshot_push.hip`)

The first test of the design of 29 December 2026 in HL02; it can stop the item. One kernel a card sums BF16 partials
in two phases in the production exchange's order: a card writes its part into the owner's host buffer, the owner
writes its reduced shard once, one handshake a step, one thread a peer polls, and piece p+1 goes out and piece p-1
comes in as one loop before piece p is summed. `--blocks 4 --pieces 4` as the 27B and NemoChonk layouts (Glimmer: 8
pieces). Arms: pull at the layout's shares, push into one card at the same shares, and pull at other shares. Every result word
is verified on the card, with data that changes each iteration. Every GPU wait ends after 100 ms. Run on 29 December
2026: `docs/evidence/2026-12-29-hl02-t1/`.

Check before believing an arm: the pull arm at the layout's shares must be within 15 % of the production exchange's
own time for the same bytes (the timeline option or `--profile-ops`).

Before the run: take `--shares` from the engine log of the current release, and find the card for `--push` with
`run_matrix.py` (the card whose reads slow the others). `--plan` prints the bytes per card without touching a device.

```sh
hipcc -O2 -mavx2 --offload-arch=gfx1100 --offload-arch=gfx1201 \
  tools/lab/radiance/hl02-host-attributes/twoshot_push.hip -o "$BIN" -lpthread -lhsa-runtime64
# three sessions, the second reversed, under an exclusive lease on the measured cards
"$BIN" --shares 64,64,0 --alt 32,96,0 --alt 0,128,0 --push 0 > OUTDIR/session1.jsonl
"$BIN" --shares 64,64,0 --alt 32,96,0 --alt 0,128,0 --push 0 --reverse > OUTDIR/session2.jsonl
"$BIN" --shares 64,64,0 --alt 32,96,0 --alt 0,128,0 --push 0 > OUTDIR/session3.jsonl
python3 tools/lab/radiance/hl02-host-attributes/analyse_twoshot.py OUTDIR/session{1,2,3}.jsonl
# the two-card pair (use C): --shares 64,64 under a lease on those two cards
```

The ready words are in host memory, written after the data flush and its read back. `--ready slot` puts them in the
card's memory: the waiting kernel did not see them there (29 December 2026), so it fails with a timeout.
