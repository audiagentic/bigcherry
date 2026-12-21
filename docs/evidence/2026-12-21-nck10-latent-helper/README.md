# NCK10 latent helper preflight

This is an experimental path. The fourth card is a helper outside TP3.
The new worker refuses this format without the Nano latent publication patch.
Use the same experimental build on both sides. No production profile is enabled.

The snapshot of the IQ8R-head RAD container had 73 layers including the draft,
512 expert IDs, top 10, and 14848 stored up/down pairs. Each projection is
768 × 4096 elements, with two E2M1 codes per byte and one E8M0 exponent per
32 elements. The host reader verified both shapes and both plane lengths for
every pair. Each costs 3342336 bytes. The router sees the 3072-wide hidden
state. The helper sees the 768-wide latent.

## What was checked

* A one-layer fake handoff on layer 5 checked BF16 publication, the ungated flag,
  clamp 16, the MX format bits, balanced publish and merge calls and the same
  collective schedule across ranks. Both dense arms ran with BF16 and mixed
  cache, with and without drafting. No payload was executed by that fixture.
* The original gfx1030 library missed quantization, grouped GEMM, clamped
  squared ReLU with quantization and the fused up projection. Compiled the
  additional units for gfx1030 with the RDNA2 compatibility header. The
  [registration run](gfx1030.txt) loaded the separately linked library,
  libr2d, libr3moe and libref with GPUs hidden. All device bands resolved at
  1, 4, 16 and 2048 rows. The same check passed against libr4d. This tests
  graph construction only. The experimental rows use the pinned Radiance
  MXFP4 kernels and MXFP8 activations. They do not substitute INT8 activations.
* The serving resolver placed three ranks and one separate gfx1030 helper for
  both arms. The [planner output](placement.txt) uses descending IDs across
  trunk layers. Each selected expert belongs to the R9700 range 408–511.

| Budget GiB | Layer–expert pairs | Stored bytes | Lowest ID |
|---|---|---|---|
| 2 | 642 | 2145779712 | 489 |
| 4 | 1285 | 4294901760 | 466 |
| 6 | 1927 | 6440681472 | 443 |
| 8 | 2570 | 8589803520 | 420 |

The budgets exclude scratch, route tables, staging and reserved memory.
Only on-card measurements can establish net cache growth. Still required
are numerical parity, no-hit and mixed routes, cancellation, actual hits,
ownership and memory release, queue and link timing, MTP, throughput and
long-context qualification. Discard a run if the helper never contributes.

### Dense prefix during worker startup

The managed `nck08-resident-01` run with 204/204/104 experts reached
the helper-off control. On the 2 GiB arm the gfx1030 measuring worker
stopped after preparing its lanes. See the helper log under
`nck-profile/h5204-quality/2-three-helper/session`. The diagnostic
`expert size disagrees with the device layout (contract -1, layout -1)`
meant that neither side found a weight pair at layer zero, expert zero.
The first layer can be dense.

The worker now probes the first populated pair in the container's
layer-major order. The planner and device must still agree on that same
pair. Empty slots are skipped. A partial pair or an empty directory fails
the check. The GPU-free slot pool test covers both dense and routed starts,
a missing half and an empty directory. The worker also compiled for all
three targets. This startup fix alone supplies no evidence of helper hits.
