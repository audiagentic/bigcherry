# Radiance GPU layouts

Start with a [shipped config](../../../../layouts/radiance/README.md)
that matches the model and cards available. Layouts are native Radiance
YAML: engine ranks run the model; optional helpers run selected MoE experts.
`bc-serve init` can suggest a compatible config. Configs have a page with a layout
diagram under their model: [Qwen3.8-27B](models/qwen3.8-27b.md#configurations),
[Qwen3.8-Flash-Next](models/qwen3.8-flash-next.md#configurations) and
[Qwen4-35B-A3B](models/qwen4-35b-a3b.md#configurations). The
[Muse Glimmer](models/muse-glimmer-1.5-30b.md) and [NemoChonk](models/nemochonk-nano-95b-a7b.md) configs are described on
their model pages.

Every key a layout may contain, and what happens without it, is in [SETTINGS.md](SETTINGS.md).
Layouts and helper arrangements already measured, with their results, are in [LAYOUTS_TRIED.md](LAYOUTS_TRIED.md).

| Example | Engine ranks | Helpers |
| --- | --- | --- |
| [Flash-Next, four GPUs](../../../../layouts/radiance/production/flashnext-4gpu.yaml) | One R9700 | RX 7900 XTX pair for hot experts and an RX 6900 XT for the tail |
| [27B, three GPUs](../../../../layouts/radiance/production/qwen27b-tp3-long-q8.yaml) | Two RX 7900 XTX cards and one R9700 | None; this is a dense model |
| [Qwen4, three GPUs](../../../../layouts/radiance/production/qwen4-tp3-iq8r.yaml) | Two RX 7900 XTX cards (cache) and one R9700; whole experts 86, 86 and 84 a layer | None; a helper card cannot be added |
| [Glimmer, three GPUs](../../../../layouts/radiance/production/glimmer15-tp3-iq8r-bf16i8.yaml) | Two RX 7900 XTX cards and one R9700 | None; this is a dense model |
| [NemoChonk, three GPUs](../../../../layouts/radiance/production/nemochonk-tp3-xtx.yaml) | Two RX 7900 XTX cards (dense rows) and one R9700 (attention and KV); all hold experts | None |

For mixed-architecture tensor parallelism, select the
ranks explicitly. Automatic rank selection groups cards by architecture.
Start with the [shipped 27B Q8 config](../../../../layouts/radiance/production/qwen27b-tp3-long-q8.yaml)
if your cards match, then run `bc-serve explain qwen27b-tp3-long-q8 --model-root DIR`
to check the rank assignments before starting.

GPU addresses come from host discovery, not from a config. Layouts name
card architectures and roles; actual memory budgets depend on the matched
model and measured plan. Use `bc-serve explain` to inspect a layout without
starting a server. See the [runbook](RUNBOOK.md) for configuration and launch.

`bc-serve` writes the [serving manifest](SERVING_MANIFEST.md) and passes
sealed admission to the engine and role-specific settings to helpers.
See [release validation](README.md#release-validation) for the tested bundles.
