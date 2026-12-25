# Radiance GPU layouts

Start with a [shipped config](../../../../layouts/radiance/README.md)
that matches the model and cards available. Layouts are native Radiance
YAML: engine ranks run the model; optional helpers run selected MoE experts.
`bc-serve init` can suggest a compatible config. Configs have a page with a layout
diagram under their model: [Qwen3.8-27B](models/qwen3.8-27b.md#configurations),
[Qwen3.8-Flash-Next](models/qwen3.8-flash-next.md#configurations) and
[Qwen4-35B-A3B](models/qwen4-35b-a3b.md#configurations). The
[Muse Glimmer](models/muse-glimmer-1.5-30b.md) configs are described on the model page.

| Example | Engine ranks | Helpers |
| --- | --- | --- |
| [Flash-Next, four GPUs](../../../../layouts/radiance/production/flashnext-4gpu.yaml) | One R9700 | RX 7900 XTX pair for hot experts and an RX 6900 XT for the tail |
| [27B, three GPUs](../../../../layouts/radiance/production/qwen27b-tp3-long-q8.yaml) | Two RX 7900 XTX cards and one R9700 | None; this is a dense model |

For mixed-architecture tensor parallelism on Radiance 2.6.0, select the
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
