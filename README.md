# BigCherry

BigCherry builds, patches and tests LLM inference engines against pinned
upstream releases. The main focus is **Radiance** on heterogeneous AMD
systems: RDNA2 and RDNA3 GPUs run alongside RDNA4, with remote MoE experts
distributed across cards. **llama.cpp** remains an active secondary engine.

## Engines and changes

| Engine | Upstream pin | Catalogued changes | Main additions |
| --- | --- | --- | --- |
| [Radiance](docs/reference/engines/radiance/README.md) | **v2.4.1** | **61 patches**, 6 components | RDNA2/3/4 kernels, remote experts, placement and serving manifest |
| [llama.cpp](docs/reference/engines/llamacpp/README.md) | **b11552** | **150 patches** | HIP kernel tuning, measured dispatch, multi-GPU reductions |

**Radiance.** The `libr2`, `libr3`, `bc-gfx12` and `bc-iqr` components add kernels
for different AMD generations. Remote-MoE workers exchange routed expert
results with the engine over pinned host memory. The main validated engine
patches provide the remote hand-off and a HyperConn up-mix kernel selector.
The released bc-radiance 2041.x line uses upstream Radiance v2.4.1 and
native Radiance YAML. The admitted configuration and device/helper plan are
recorded for replay; matched multi-card quality and performance qualification
remains outstanding.
[Components and patches](docs/reference/engines/radiance/ENHANCEMENTS.md).

**llama.cpp.** BigCherry records real HIP matrix operations, measures kernel
candidates and replays selected implementations, falling back to upstream
dispatch on a miss. Patch packages add dispatch hooks, kernel geometry
controls, adaptive AllReduce and selected AMD kernel fixes.
[Main changes](docs/reference/engines/llamacpp/README.md) ·
[Patch catalogue](docs/reference/engines/llamacpp/PATCHES.md).

Package counts include experimental, superseded and rejected work, not only
patches selected for production. Radiance has 43 validated patches;
llama.cpp has 70.

## Radiance v2.4.1 benchmarks

The [REL02 candidate](docs/evidence/2026-11-30-rel02-2.4.1-regression/README.md)
was tested on these layouts. The results are for that build and setup.

- [Qwen3.8-27B](docs/reference/engines/radiance/models/qwen3.8-27b.md):
  2,286 tok/s at 44K document prefill, 121.8 tok/s single-stream and
  290.1 tok/s across six streams. Speed was measured under the former R9700
  undervolt. A separate BF16 comparison measured 0.000836 mean KLD and
  97.852% top-1 agreement.
- [Qwen3.8-Flash-Next](docs/reference/engines/radiance/models/qwen3.8-flash-next.md):
  3,707 tok/s document prefill, 2,424 tok/s Long-7 and 2,481 tok/s Long-8
  at stock power with live placement off.

[Build and use](GETTING_STARTED.md) ·
[Technical reference](docs/reference/README.md) ·
[Evidence](docs/evidence/) ·
[Current designs](docs/planning/)
