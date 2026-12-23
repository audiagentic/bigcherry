---
id: RUM72
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-23T23:54:46.894053+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: L
priority: P2
---

# Run BC Radiance like upstream Radiance: Docker image, compose files and one build command

## Description

Owner, 2026-12-24: "I want it to eventually match radiance deployment so we can just mimic what it does."

Upstream offers three ways to run Radiance. Our fork (RUM70) should offer the same three, with the same commands and our changes built in.

| Upstream 2.12.1 | Our fork |
|---|---|
| Image `stilldeadcode/radiance`, built by `docker/build.sh` from the `Dockerfile` | Our image, from the same two files with small edits |
| `deploy/compose`: one compose file and one `radiance.yaml` for 1, 2 or 4 cards, several models behind one port | The same form for our cards: two XTX; two XTX and an R9700; all four |
| `./build.sh` from source | The same command builds the engine, our kernel libraries, the helper worker and bc-serve |
| Quick start in the README | The same steps with our names |

**Done means** that a person with a supported card, the GPU driver and Docker follows the README and gets a working server, with no ROCm and no BigCherry on the machine.

This is design only for now. It builds on RUM70 (public source and build script) and RSC52 (layouts outside releases).

## Steps

Owners are proposals. Nothing starts before the owner's decisions below and RUM70 step 5.

1. **Trial image, not published.** Edited Dockerfile on ROCm 7.2.4, built once from a generated fork branch. Record time, disk use, size, and whether the kernels equal the release's. codex-rum64-212. M.
2. **Packaging edits in the generator**, with check C extended. codex-rum64-212. M.
3. **Compose files and examples** for two and three cards. codex-nck13, after RSC52 step 1. M.
4. **bc-serve in the container** for the four-card layout. bigcherry-2. M.
5. **Build and publish in CI** for each release. codex-rum64-212. M.
6. **Clean-machine test**, then the quick start goes into the public README. bigcherry-4, one card session. S.
7. **ROCm 10.1**: compare, then move release and image together. Own item when it starts. L.

The smallest useful result is steps 1 to 3, 5 and 6 without step 4: an image that serves four of our five production models.

## Detailed Solution & Technical Design

### How our changes get into upstream's files

The generator (RUM70) adds one more commit, "BigCherry packaging", between our patches and the release commit. It edits upstream's own files, and its source is kept in BigCherry under `engines/radiance/fork/`:

| File in the fork | Edit |
|---|---|
| `Dockerfile` | ROCm version and base image, default GPU targets, one step that builds our components, our labels |
| `docker/build.sh` | Image name and default GPU targets |
| `build.sh` | Calls `bigcherry/build.sh` after the engine is built |
| `README.md` | A block at the top: what this fork is, that it is not upstream's product, the quick start. Upstream's text stays below |
| `deploy/compose/` | Our files beside upstream's |

Each edit names the exact text it replaces and must apply once. If upstream changes that text, the pin bump fails there and not at a user. These edits are not patches of the engine: they do not change the source identity of a build and cause no release. RUM70's check C then allows exactly these paths beside `bigcherry/`.

`bigcherry/build.sh` from RUM70 step 5 is the only place that knows how our components are built. The Dockerfile and the root `build.sh` both call it.

### Kernels

| Card | Our libraries | Upstream's image has kernels for it |
|---|---|---|
| RX 7900 XTX, gfx1100 | libr3d-bc, libr3d, libgeneric_gfx11, spechub_gfx11 | yes, generic RDNA3 |
| R9700, gfx1201 | libr4d-bc, libr4d | yes |
| RX 6900 XT, gfx1030 | libr2d-bc, libr2d, libgeneric_gfx1030; helper only | no |

The first image supports these three chips, like our releases. Our component copies of libr3d and libr2d have the same file names as upstream's. The build must install one of each, and a test checks which.

Other RDNA3 and RDNA4 cards could use upstream's kernels without ours. That is not promised, because we cannot test it.

### ROCm version

| | 7.2.4, as in our releases | 10.1, as in upstream's image |
|---|---|---|
| Kernels | Expected to equal the measured release; step 1 checks it | New compiler. All kernels change, so speed and output checks are needed again |
| Upstream's Dockerfile | Base image tag differs; the stage that rebuilds LLVM is left out, as it patches LLVM 24 | Unchanged |
| Base image | `rocm/dev-ubuntu-24.04:7.2.4-complete`, 7.4 GB compressed | `10.1.0-full`, 8.8 GB compressed |
| Our chips | Supported in use | gfx1030, gfx1100 and gfx1201 are in AMD's [10.1 list](https://rocm.docs.amd.com/en/docs-10.1.0/compatibility/compatibility-matrix.html) |

**Recommendation:** start with 7.2.4, so that the image is the release we measured. Move to 10.1 later for releases and image together, never only one of them. Only then is our Dockerfile nearly the same as upstream's.

The image brings its own ROCm libraries. The host needs only a driver that works with them. Step 6 records the driver it was tested with, and the README names it.

### What works with a plain radiance.yaml, and what needs bc-serve

The engine ignores YAML sections that start with `x-`. One file can therefore serve both ways.

| Feature | Plain `radiance --config` | bc-serve |
|---|---|---|
| Our kernels, 16/8 cache, three-card splits, pipelined prefill, nearest resume, drafting | yes, normal keys | yes |
| Several models behind one port | yes | no, one model |
| RAM cache | yes; `prefix-cache-mib` states the size | size computed from the host's memory |
| Host memory for experts | `host-pool-mib` states the size | same, or planned |
| Exchange tuning (`tune-pin`) | the variable `RADIANCE_TUNE`, for all models of the server | per layout |
| Card order | order of the visible cards, set in `.env` | chosen by card type |
| Helper cards for experts (Flash-Next on four cards) | no | yes |
| Learned expert placement, check of the memory plan | no | yes |
| Power profiles | no | not in a container: they need write access to the host's card settings |

So 27B, NemoChonk, Glimmer and Qwen4 can use upstream's form: one server, several models, loaded when asked for. Only Flash-Next on four cards needs bc-serve. NemoChonk has run this way in lab tests; the other three have to be checked.

Open point for step 3: one server with models on two XTX and models on all three cards. It must be shown that a two-card model gets the two XTX and not the R9700.

### Compose files

| File | Cards | Models | Starts |
|---|---|---|---|
| `bc-2xtx.yaml` | two XTX | Glimmer, Qwen4 | `radiance` |
| `bc-2xtx-r9700.yaml` | two XTX, R9700 | 27B, NemoChonk, Glimmer, Qwen4 | `radiance` |
| `bc-4gpu.yaml` | all four | Flash-Next | `bc-serve` |

They copy upstream's service definition: loopback address, API key required, no extra rights, read-only models folder, health check. `.env` gains the order of the cards. The four-card file also needs a writable folder for the measured plan and enough shared memory for the helper mailbox. Step 4 finds what else bc-serve needs in a container.

### Examples although releases carry no layouts

Upstream's examples are files in the repository, not in the image. We do the same.

- The image and the runtime bundle hold no layout. The engine never looks for one by itself.
- The examples under `deploy/compose` are written by the generator from the production layouts in BigCherry at the release commit, with the sizes a plain start needs filled in. They are not kept by hand.
- The user copies them and owns the copy.
- A changed layout makes no release. The examples follow with the next release.
- Flash-Next's expert heat file goes beside its example.

RUM70's `[fork]` list names the old layout and heat folders. RSC52 step 1 has to take them out.

### Building and publishing

A workflow in BigCherry builds the image from the public tag, after RUM70 has pushed it, and publishes it. Before publishing it checks that the kernels equal those of the release bundle (`kernel_code_compare`), that the host tests pass, and that no file in the image contains private text.

- Tags: the release version, never moved, and `latest`.
- A release with an unchanged runtime key gets a new tag on the same image.
- A failed image build does not hold up the release. RUM70's report names it.

Whether GitHub's own runners can do it is open. Our CI spreads the engine and the libraries over several jobs because of their time limits, and the base image is large. Step 1 measures it. If it does not fit, a runner on the owner's machine is needed.

### README and licences

The name is `bigcherry-radiance`, never `radiance` alone. The first lines say that this is a modified version and link to upstream. `LICENSE` and `NOTICE` stay. Upstream's script that lists the licences of all libraries in the image runs unchanged and fails if a file has no known origin.

The quick start must also say where to get each model file. Some of ours were converted here. Those need a public file or a recipe the reader can run, or the example is left out.

### Decisions for the owner

| Decision | Recommendation |
|---|---|
| Where the image is published | GitHub's registry, `ghcr.io`, beside the source. CI can publish there without a new key; the owner makes the package public once. Docker Hub is where upstream is, but needs an account and a token in CI |
| ROCm 7.2.4 first, or wait for 10.1 | 7.2.4 first |
| Which cards are supported | The three we own |
| Whether converted model files are published, and where | Decide for each model; licences differ |
| Where the image is built, if GitHub's runners are too small | After step 1 |
| A second machine for the clean test | Use one if available. Otherwise this host with an empty folder and only Docker |

## Code Samples & Guidance

```dockerfile
# edits to upstream's Dockerfile (ROCm 7.2.4 form)
ARG ROCM_VERSION=7.2.4-complete
ARG GPU_TARGETS=<the targets the release's engine build uses>
# stage llvm: removed; HIP compiler = /opt/rocm/lib/llvm/bin/clang++, no repeatable-VOPD options
# stage build, after "cmake --install":
RUN sh bigcherry/build.sh --components-only --prefix /stage/opt/radiance --targets gfx1100,gfx1201,gfx1030
# stage test: also our components' host tests
# stages rootfs, runtime: unchanged; ENTRYPOINT ["radiance"], bc-serve on PATH
```

```text
generate(release):                       # RUM70, one step added
    P  = upstream tag + our patches
    P' = commit(P + packaging edits)     # each edit applies exactly once, or fail
    B  = commit(P' + bigcherry/ + examples written from the production layouts)
    check C: B differs from P only in bigcherry/ and in the listed packaging paths

example(layout):                         # plain start
    keep models.*, server.kernels
    host-pool-mib, prefix-cache-mib = values from the layout's recorded plan
    RADIANCE_TUNE = x-bigcherry.tuning.tune-pin   # refuse if two models in one file differ
    refuse if the layout has helpers     # needs bc-serve
```

## Files

- engines/radiance/fork (new): packaging edits, README block, compose templates
- tools/bigcherry/release/engine_fork.py: packaging commit, examples, check C
- tools/bigcherry/release/engine_fork_build.py (RUM70 step 5): `--components-only`
- .github/workflows/radiance-image.yml (new)
- docs/reference/build/ENGINE_FORK.md, RELEASES.md

## Validation

Smallest disproving test (step 1): build the image from a generated branch on ROCm 7.2.4 and compare the kernels with the release bundle. If they differ, the image is a different product from the one we measured, and the cause is found before anything else.

Then:

1. Without a card: every library in the image resolves inside it, `radiance --config FILE --check` passes for each example, and the image holds no layout, key or host path.
2. On cards, under the lease: each example starts and answers. A short greedy reply equals that of the installed release with the same settings.
3. Speed with 1 and 8 clients is within the repeat spread of the installed release.
4. **Clean-machine test, the pass condition.** A script runs the README's commands and nothing else: pull without a login, clone the public fork, copy the compose folder, fill in `.env`, start, wait for health, ask every model, stop. The machine has the driver and Docker, but no ROCm and no BigCherry. After a restart of the container the models answer again.
5. From source: `./build.sh` in a fresh clone gives the same set of libraries and programs as the bundle.

Stop rules: kernels differ from the release; the container needs full host rights; a step of the README needs knowledge that is not in it.

## Effort & Risk

Large, but in parts that are useful alone.

Risks:
- **Upstream moves fast.** 2.13.0 appeared one day after 2.12.1. Few and exact edits keep the pin bump small.
- **Public expectations.** An image invites users with other cards and models. The README states what is tested.
- **bc-serve was written for a host.** It checks cards, memory limits and its own installation. Some checks may refuse in a container.
- **ROCm 10.1** changes every kernel. It needs the full kernel and speed checks, so it stays separate.
- Building from two places, release bundle and image, can drift. The kernel comparison before each publication catches that.

## Standards

- BigCherry stays the only source; nothing is edited in the fork
- No layout in a release or an image (RSC52)
- No model name or hand-picked size in the engine
- docs/reference/engines/radiance/KERNEL_LIBRARIES.md
- Apache 2.0: changed files are named, NOTICE is kept

## Acceptance Criteria

- The clean-machine test passes with the published image and the public README.
- Upstream's commands work in the fork: `docker/build.sh`, `./build.sh`, `docker compose -f FILE up -d`.
- The image's kernels equal those of the release with the same version.
- Each production model has an example that starts, or the README says why not.
- A new release publishes its image without manual steps.
- A pin bump that breaks a packaging edit fails in CI and names the edit.

## Notes

2026-12-24 (AEDT): created on the owner's direction, as a follow-on of RUM70. Read for it: upstream v2.12.1 `Dockerfile`, `docker/build.sh`, `build.sh`, `docs/DOCKER.md`, `docs/MULTIMODEL.md` and `deploy/compose`. Image tags and sizes from Docker Hub the same day; upstream's own image is 0.52 GB compressed, our runtime bundle 0.28 GB. GitHub's registry allows [10 GB a layer and 10 minutes for an upload](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry). Nothing was built or started.

## Change Log

- 2026-12-23T23:54:46.894053+00:00 (created-by): Created by bigcherry-3
- 2026-12-23T23:54:47.015432+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
