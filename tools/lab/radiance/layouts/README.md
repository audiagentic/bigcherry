# Lab layouts

Variants of shipped serving configs to try and time; none ships. Each file says what it changes (`variant-of`, `differs`)
and authors no VRAM budget: the planner derives them.

    tools/lab/radiance/step-split.sh BUILD tools/lab/radiance/layouts/NAME.yaml OUT

| Layout | Question |
|---|---|
| `flashnext-4gpu-no-tail` | What the RX 6900 XT tail contributes to `flashnext-4gpu`. |
| `qwen4-r9700-iq4r-2xtx-helpers` | Whether two XTX expert helpers beat the R9700 alone (IQ4R). |
| `qwen4-r9700-iq8r-2xtx-helpers` | The same with IQ8R. Needs `iq8r` in gfx1100's `formats` (`archs.yaml`). |
| `qwen4-tp2-xtx-iq4r-r9700-helper` | Whether an R9700 expert helper speeds the XTX pair. |

The Qwen4 layouts name no expert heat file: no Qwen4 heat ships. Add one before the run, measured with
`qwen4-multigpu/measure_heat.py` (raw counts, kept under `<work-root>/heat/`):

    python3 tools/lab/radiance/arm_yaml.py --base NAME.yaml --out ARM.yaml --set x-bigcherry.handoff.heat=FILE

State on 2026-12-17: all four pass `bc-serve explain` (native admission only, no card). `explain` derives no budgets and
does not check helper formats, so whether each one plans is known only from a start.
