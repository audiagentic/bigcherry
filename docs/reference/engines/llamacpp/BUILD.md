# Building the deprecated llama.cpp lane

Run commands from the repository root. Development on this lane is deprecated.

## Build from source

```bash
PYTHONPATH=tools python -m bigcherry --engine llamacpp patches
PYTHONPATH=tools python -m bigcherry --engine llamacpp pull --ref <upstream-revision>
PYTHONPATH=tools python -m bigcherry --engine llamacpp audit
PYTHONPATH=tools python -m bigcherry apply --source bigcherry
PYTHONPATH=tools python -m bigcherry generate --arch all
```

`pull` selects an upstream revision; `audit` checks the unpatched tree
before the overlay and anchored patches are applied. `generate` produces
measured-dispatch candidate artefacts. See the
[pin and rebase reference](../../build/PIN_BUMP.md).

Builds select a source, build profile and platform:

```bash
PYTHONPATH=tools python -m bigcherry build \
  --lane <source>:<build>:<platform> \
  --binary-relative-path bin/llama-server
```

Record and tune builds use a candidate inventory. Replay builds also need
a winners cache. The selected recipe specifies those requirements.
See the [build reference](../../build/BUILD.md) and
[patch catalogue](PATCHES.md).

### HIP dispatch

| Build mode | Input | Behaviour |
| --- | --- | --- |
| Native | — | Upstream kernel selection |
| Record | `GGML_HIP_DISPATCH_DB` | Records operation signatures |
| Tune | `GGML_HIP_DISPATCH_DB` | Measures eligible kernels |
| Replay | `GGML_HIP_DISPATCH_CACHE` | Uses promoted winners; falls back to native on a miss |

Record, tune and replay are separate compile-time modes, not runtime switches.
Tune mode needs additional GPU memory for measurements. Record and tune data
is flushed on clean process exit.
