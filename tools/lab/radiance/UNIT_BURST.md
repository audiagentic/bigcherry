# Experimental burst and ordered step-pressure stress

Use `--hammer --burst --burst-duty DUTY --burst-period-ms PERIOD_MS`.
Supply measured serving timing; there are no built-in rhythm constants.
Event calibration determines launches in the active phase and the worker
sleeps to the period boundary after each synchronized output-hash check.
A missed boundary is NONPASS. `--check-seconds` is used only by the
original steady hammer. The existing minimum mean-power and stock
reference checks still apply.

`--coverage` requires the `step_coverage` family and one worker.
The single default stream runs native independent fixtures for
RMSNorm, GDN scan, a device-ring KV store, recurrent state update,
and argmax surrounding the attention prefill. Per-fixture output
fingerprints are checked. BF16/F32 fixtures use bounded nonzero patterns;
the recurrent state is snapshotted and reset before each replay. Each fixture's baseline hash is also recorded and checked against the
matched stock arm, so a stable but wrong candidate output cannot pass.
Within-run fixture mismatches include their elapsed time. The
calibration times the whole ordered step, not only the primary kernel. This is not real tensor dependencies,
host-mapped KV, full model footprint, mixed-context paging or TP3.

`--dma-mib MIB` adds a caller-sized pinned H2D and D2H pair on a
separate nonblocking stream per burst: link pressure only, not actual
multi-rank reduction. This tool never writes any power control.

Card-free build (one build at a time):
```sh
nice -n 19 python3 tools/lab/radiance/unit_harness.py build \
  --family step_coverage --arch gfx1201 --release RELEASE --out STEP_BUILD
```

Stock first, under the approved caller-held GPU lease and verified
factory power readbacks:
```sh
python3 tools/lab/radiance/unit_harness.py stress BURST_STOCK_OUT \
  --bdf BDF --minutes MINUTES --workers 1 --hammer --burst \
  --burst-duty DUTY --burst-period-ms PERIOD_MS --coverage \
  --dma-mib DMA_MIB --calibrate-iterations CAL_ITERS \
  --min-mean-power-fraction LOAD_FRACTION \
  --telemetry-seconds TELEMETRY_SECONDS --build STEP_BUILD
```

Repeat stock with a fresh output, matched parameters and
`--reference BURST_STOCK_OUT/stress.json`. The known-bad combined
profile control runs ONLY after stock passes and inside the existing
approved, reversible named-profile transaction owner; use the identical
child arguments, another fresh output, and stock reference. Save applied
controls and exact restoration receipts. A control must produce a
kernel hash/oracle mismatch before candidate checks are meaningful.
Steady/burst PASS alone never qualifies a production undervolt.
