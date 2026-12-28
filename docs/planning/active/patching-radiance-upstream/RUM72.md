---
id: RUM72
order: 10
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-23T23:54:46.894053+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: L
priority: P1
---

# Run BC Radiance the way upstream is run, with every BigCherry feature available and documented

## Description

**Later.** Set aside by the owner on 28 December 2026. Resume when the owner asks for the deployment work (image, compose files, quick start) again. Open, but nobody works on it now.

Owner, 2026-12-24:

- "I want it to eventually match radiance deployment so we can just mimic what it does."
- "We shouldn't publish our layouts but we should use them as examples in the docs."
- "We can add all our own launching and config if needed - but we should provide similar mechanisms to upstream, not exactly the same is ok. We want all our features available and documented."

So our fork (RUM70) offers the same kinds of mechanism as upstream. Our launcher and our config sections are part of it, not an extra.

| Upstream 2.12.1 | Our fork |
|---|---|
| Image `stilldeadcode/radiance`, built by `docker/build.sh` from the `Dockerfile` | Our image, from the same two files with small edits. It starts our launcher; `radiance` is in it too |
| `deploy/compose`: one compose file and one `radiance.yaml` for 1, 2 or 4 cards | One compose file for each card setup. It reads the user's own folder of configs; the docs show an example for each model |
| Several models behind one port, loaded on request | The same through `bc-serve front` (RSC38), each model with its own cards, helpers, memory sizes and power profile |
| `./build.sh` from source | The same command builds the engine, our kernel libraries, the helper worker and bc-serve |
| Quick start in the README, one page for each topic | The same, plus a feature page made from our catalogue |

**Done means:**

1. A person with supported cards, the GPU driver and Docker follows the README and gets a working server, with no ROCm and no BigCherry on the machine. This includes Flash-Next with its helper cards.
2. Every feature in our releases can be turned on from the image, and the feature page says how, for which models, and whether it is proven.

This is design only for now. It builds on RUM70 (public source and build script), RSC52 (layouts outside releases), RSC38 (front) and RSC49 (what really runs).

## Steps

The private build is blocked on the execution environment. RUM70 step 5 landed in #3664. The lead schedules the builders. Public distribution needs a separate decision.

1. **Trial image, not published.** First check for a usable builder and daemon. This container has no Docker, Podman, Buildah or Docker socket. The owner must provide a host shell with a working container runtime or an accessible builder and a GPU-capable runtime host for step 2. Verify builder access there before scheduling either step. Use the edited Dockerfile on ROCm 7.2.4, built once from a generated fork branch. Record time, disk use, size, and whether the kernels equal the release's. bigcherry-4 under the build lease. M.
2. **bc-serve in a container**, by hand in the trial image: Flash-Next with helpers, then Glimmer, on the cards. This is the riskiest part, so it comes before the rest. bigcherry-2. M.
3. **Packaging edits in the generator**, with check C extended. bigcherry-4. M.
4. **`bc-serve front`**: RSC38 step 3, with the access rule below. Owner as in RSC38. L, not counted here.
5. **Compose files, and the page with example configs**, for the three card setups. It includes Flash-Next starting without a heat file (see Examples). bigcherry-4, after RSC52 step 1. M.
6. (done, 28 December) **Feature page** and its checks. bigcherry-4, with RSC49's report. M. It needs no image and can start now.
7. **Build and publish in CI** for each release. bigcherry-4. M.
8. **Clean-machine test**, then the quick start goes into the public README. bigcherry-4, one card session. S.
9. Dropped, 27 December: ROCm 10.1. It gets an item of its own when it starts.

If RSC38's front is late, the first image can start one config with `bc-serve serve`. Changing the model then means changing one line in `.env` and restarting. That is a stopgap, not the end state.

### Step 6 as built (28 December, bigcherry-2; reviewed by bigcherry-3)

Core tests: every patch and component of production is in a feature's `provider`; launcher keys are known; every example
parses and none names a layouts path (a placeholder of the reader's own stands for the heat file). The CI radiance job
checks every engine key against `core/config.cpp` (`analysis/feature_keys.py`); a wrong key from a catalogue-only change
shows at the next engine pull request. Examples come from production layouts first. A feature without a record reads "no
recorded test yet". `engine-fork generate` puts the release's page at `bigcherry/docs/BIGCHERRY_FEATURES.md`.

### Detail of the open steps (27 December, checked against the code by codex-rum64-212)

Step 6 already has analysis/feature_page.py, test_feature_page.py and BIGCHERRY_FEATURES.md. Check regeneration and fork inclusion first. Validate the emitted YAML against current production settings, cover automatic and mixed launcher controls, and verify that only an acted record with a release and evidence link is called proven. The first displayed kernel example is single-rank. Keep documentation examples out of the image configuration payload and align with RSC52.

Refresh the image design against the 2.13 pin before using the 2.12.1 Dockerfile notes. Check builder access, then private install and receipt, executable paths, mount permissions, provider loading and offline admission before any start. Test only new runtime boundaries. Keep public publishing, credentials and registry choice separate from the private build. Defer ROCm 10.1.

## Detailed Solution & Technical Design

### How our changes get into upstream's files

The generator (RUM70) adds one more commit, "BigCherry packaging", between our patches and the release commit. It edits upstream's own files, and its source is kept in BigCherry under `engines/radiance/fork/`:

| File in the fork | Edit |
|---|---|
| `Dockerfile` | ROCm version and base image, default GPU targets, one step that builds our components, start command, our labels |
| `docker/build.sh` | Image name and default GPU targets |
| `build.sh` | Calls `bigcherry/build.sh` after the engine is built |
| `README.md` | A block at the top: what this fork is, that it is not upstream's product, the quick start, the link to the feature page. Upstream's text stays below |
| `deploy/compose/` | Our files beside upstream's |
| `bigcherry/docs/BIGCHERRY_FEATURES.md` (step 6, done), `docs/BIGCHERRY_EXAMPLES.md` | New, generated |

Each edit names the exact text it replaces and must apply once. If upstream changes that text, the pin bump fails there and not at a user. These edits are not patches of the engine: they do not change the source identity of a build and cause no release. RUM70's check C then allows exactly these paths beside `bigcherry/`.

`bigcherry/build.sh` from RUM70 step 5 is the only place that knows how our components are built. The Dockerfile and the root `build.sh` both call it.

### Starting: our launcher first, plain radiance also there

The image starts `bc-serve front` on a folder of configs. A request names a model; the front stops the loaded one and starts the named one with everything its config says. This is upstream's "several models behind one port", done by restart (RSC38 has the design and the reasons).

| | `bc-serve front` (default) | `radiance --config FILE` (upstream's way) |
|---|---|---|
| All our kernels, 16/8 cache, three-card splits, pipelined prefill, drafting | yes | yes, normal keys |
| Helper cards, expert placement by use, live moves | yes | no |
| Memory sizes | measured and computed for each config | stated by hand |
| Exchange tuning (`tune-pin`) | per config | the variable `RADIANCE_TUNE`, for the whole server |
| Cards | chosen by type | order of the visible cards |
| Power profiles | yes, see below | no |
| Several models | one loaded at a time, any config | several at once if they fit, unloaded and parked by upstream's rules |

The engine ignores YAML sections that start with `x-`, so a config without helpers can also be read by plain `radiance`, once its memory sizes are filled in. We document that path, and test it with one example. We do not write every example twice.

**Access.** The engine behind the front listens on the container's own address only. The front holds the public port, so it has to check the API key itself, also for the model list and before a swap: otherwise anyone could stop a running model. It refuses to listen on a network address without a key. RSC38 does not say this yet; it is added there with step 4.

### What bc-serve needs in a container

Our own agent container already runs bc-serve as a normal user, with helpers and power profiles. So the needs are known, though not yet tried in an image this small:

| Need | How the compose file gives it |
|---|---|
| Cards | `/dev/kfd`, `/dev/dri`, the two group ids, as upstream does |
| Work folder: measured plans, saved placement, power records | one named volume, writable |
| Helper mailbox | shared memory size stated in the file. Step 2 measures how much Flash-Next needs |
| Pinned memory | `memlock` unlimited, as upstream does |
| Proof of the installed release | the image build writes the same receipt as `bc-release install` |
| Clean stop, so that power is restored and conversations are saved | stop time from the session's own limits, not upstream's 60 seconds unless that is enough |
| Power profiles | an optional second file, `bc-power.yaml`. It mounts only the settings folders of the cards as writable |

Power stays optional because it needs work on the host: the settings must be enabled in the driver and writable for the container's user. Without the second file every config runs at stock power. bc-serve must then say so in one line and go on, also when the config names a profile. Step 2 checks what it does today.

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

**Recommendation:** start with 7.2.4, so that the image is the release we measured. Move to 10.1 later for releases and image together, never only one of them.

The image brings its own ROCm libraries. The host needs only a driver that works with them. Step 8 records the driver it was tested with, and the README names it.

### Compose files

| File | Cards | Models with an example in the docs |
|---|---|---|
| `bc-2xtx.yaml` | two XTX | Glimmer, Qwen4 |
| `bc-2xtx-r9700.yaml` | two XTX, R9700 | 27B, NemoChonk, Glimmer, Qwen4 |
| `bc-4gpu.yaml` | two XTX, R9700, RX 6900 XT | all five, Flash-Next with helpers |
| `bc-power.yaml` | added to any of them | power profiles |

They follow upstream's service definition: loopback address, API key, no extra rights, read-only models folder, health check, the same names in `.env`. They mount an empty `configs` folder that the user fills. The front picks the cards by type, so a two-card model gets the two XTX in every file.

### Example configs are documentation, not files

Owner, 2026-12-24: our layouts are not published, but the docs use them as examples.

- The fork, its runtime bundle and the image hold no layout and no heat file.
- One page, `docs/BIGCHERRY_EXAMPLES.md`, shows a complete config for each production model as a text block, with a line on what each setting is for. The user copies the block into the `configs` folder and owns it from then on.
- The generator writes the blocks from the production layouts at the release commit, so they are never typed twice. Comments about our own runs and machines are left out.
- A changed layout makes no release. The page follows with the next release.
- `bc-serve init` picks from shipped configs. Without any, it has to point to the page instead of failing without a reason.

**Flash-Next needs one change first.** Today bc-serve refuses helpers without a heat file, which says which experts are used most. Users will not have ours. So with `learned-placement` on and no heat file, the first start must place the experts in plain order and record their use, and the next start uses that record. The recording and the ranking exist; only the first start is missing. The first session is slower. Step 5 measures by how much, and the page says so.

**Calibration rows go by layout name.** Four rows of `calibration.yaml` apply only to a config named `flashnext-4gpu`: cache floor, RAM cache size and tail size. Under another name the same config gets other sizes. RSC52 step 1 moves the four values into the layout itself, so the example carries them. Until then the page tells the user to keep that name.

### What stays out of the fork

| Left out | Why |
|---|---|
| `engines/radiance/configs`, `tools/lab/radiance/heat` | layouts and heat files |
| `serving/release_testdata` | the test archive holds copies of two layouts |
| `serving/golden/rsc02_resource_parity.json`, `live_policy_derive.golden` | results computed from our layouts |
| `tools/tests/fixtures/calibration` | measurements of our four-card layout |

The tests that read these files stay in the source but are not run in the fork; `bigcherry/build.sh` names them. They still run in BigCherry for every release. `calibration.yaml`, `archs.yaml` and `helper_profile.yaml` stay: the launcher needs them, and they hold no layout. Layout names in comments, test sources and patch notes stay too.

A check refuses the publication if a file in the tree is a layout, wherever it lies: a YAML with both `models` and `cards` or `x-bigcherry`, a heat file, or an archive holding either. The example page is the only exception.

**No release page before the bundle is clean.** Today's bundle carries configs and heat files. The fork gets no release page and no image until RSC52 has taken them out. The first published README and tag must therefore not promise a download.

### Feature page

Today three places describe our features: `radiance_catalog.py` (38 entries, with the YAML keys and the patches of each), `models/features.md` (written by hand on 2026-12-22, already older than the pin) and RSC49's tables. The page is made from one of them, the catalogue, and replaces the hand-written tables.

Each catalogue entry gets three more fields: a plain title, one sentence on what it does for the user, and a short YAML example. The page then shows, for each feature:

| Part | Source |
|---|---|
| What it does, how to turn it on | the catalogue |
| On by itself, or by a key | the catalogue's keys; no key means automatic |
| Works with bc-serve only, or also plain | derived: keys under `x-bigcherry` need bc-serve |
| Which production models use it | the production layouts |
| Proven, for each model | the record of RSC49's report: `acted` on a named release, with a link to the evidence |

Words for the last part, never chosen by hand:

| Word | Rule |
|---|---|
| proven | the report says `acted` for this model, and a record of its effect is linked |
| runs, effect not measured | `acted`, without such a record |
| not proven | no run on record |
| not supported | the model's code does not read the setting, or kernels are missing |
| does not apply | RSC49's reasons, such as a dense model |

A proof names its release. After a pin bump it stays, with that older release shown, until a new run replaces it.

**It cannot drift, because these fail in CI:**

1. a patch or component of the production recipe that belongs to no feature;
2. a key we add, under `x-bigcherry` or in the engine, that belongs to no feature;
3. a key in the catalogue that neither the launcher nor the engine knows;
4. an example that `bc-serve explain` or the config reader refuses;
5. a committed page that differs from the generated one.

Diagnostic and experimental entries go into a separate short list: what they are for, and that they are in the source but not in the image. Proposals are left out.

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

Decided on 2026-12-24: our launcher and config sections ship in the image; the mechanisms are like upstream's, not identical; all our features are available and documented.

The lead confirmed these private trial inputs on 25 December. Use ROCm 7.2.4, two RX 7900 XTX cards, an R9700 and a 6900 XT. Mount local Flash-Next and Glimmer weights read-only. Use this host with clean isolated mounts if a spare is unavailable. The container may adjust GPU power settings. Record the initial settings and restore them on exit, including failure.

1. bigcherry-4 selects one generated fork release with its matching upstream commit, bundle, checksum and receipt. Work from a disposable checkout. Build locally with the cards hidden. Keep model data, credentials and host layouts out of the image. Capture build time, peak disk use and compressed and unpacked sizes.
2. Compare the device code by kernel against that release on all three architectures and check the launcher and helper executables. Stop before card use on missing files, a source mismatch or unexplained code differences. Hand bigcherry-2 the local image ID, build log, comparison and launch command.
3. Under the GPU lease, bigcherry-2 starts Flash-Next with helpers first, then Glimmer. Check health, a known answer, effective ranks and helper activity, stop and restart. Record failure logs and verify clean teardown before changing models. A single-config run can exercise the image while RSC38 is pending. The public clean-machine test still requires the full README flow.

Open publication and infrastructure decisions follow. No registry push, weight upload or public visibility change is part of this trial.

| Decision | Recommendation |
|---|---|
| Where the image is published | GitHub's registry, `ghcr.io`, beside the source. CI can publish there without a new key; the owner makes the package public once. Docker Hub is where upstream is, but needs an account and a token in CI |
| Whether converted model files are published, and where | Decide for each model; licences differ |
| Where the image is built, if GitHub's runners are too small | After step 1 |
| A second machine for the clean test | Use one if available. It must have two XTX and an R9700 to cover all but Flash-Next. Otherwise this host with an empty folder and only Docker |

## Code Samples & Guidance

```dockerfile
# edits to upstream's Dockerfile (ROCm 7.2.4 form)
ARG ROCM_VERSION=7.2.4-complete
ARG GPU_TARGETS=<the targets the release's engine build uses>
# stage llvm: removed; HIP compiler = /opt/rocm/lib/llvm/bin/clang++, no repeatable-VOPD options
# stage build, after "cmake --install":
RUN sh bigcherry/build.sh --components-only --prefix /stage/opt/radiance --targets gfx1100,gfx1201,gfx1030
# stage test: also our components' host tests
# stage rootfs: unchanged, plus the release receipt
# stage runtime: PATH has radiance, bc-serve, r3_moe_worker
ENTRYPOINT ["bc-serve", "front"]        # upstream's way: --entrypoint radiance
```

```yaml
# deploy/compose/bc-4gpu.yaml, only what differs from upstream's tp2.yaml
services:
  radiance:
    image: ${RADIANCE_IMAGE}
    command: [--configs, /configs, --model-root, /models, --work-root, /work]
    shm_size: ${BC_SHM_SIZE}             # default from the step 2 measurement
    volumes:
      - ${RADIANCE_MODELS}:/models:ro
      - ./configs:/configs:ro
      - bc-work:/work
```

```text
generate(release):                       # RUM70, two steps added
    P  = upstream tag + our patches
    P' = commit(P + packaging edits)     # each edit applies exactly once, or fail
    B  = commit(P' + bigcherry/ + feature page + example page)
    check C: B differs from P only in bigcherry/ and in the listed packaging paths
    check D: no layout, heat file or archive with one in B, except the text of the example page

example_page(production layouts):
    for each: strip comments, validate with the config reader, write as one YAML block

first start with helpers:                # new, in bc-serve
    if no heat file and learned-placement is on: seed = plain expert order; record use
    if no heat file and it is off: refuse, naming both ways out

feature_page(catalogue, contract, layouts, proofs):
    for f in catalogue where f is not proposal:
        needs_bc_serve = f has keys and all of them start with "x."
        for model in production layouts:
            r = newest proof(f, model)             # written by feature-report --run, never by hand
            status = not_supported | does_not_apply | not_proven
                   | runs(r.release) | proven(r.release, r.evidence)
    diagnostics and experiments: separate list

check_coverage():
    production patches + components - providers(catalogue)       must be empty
    contract keys + options our patches add - keys(catalogue)    must be empty
    keys(catalogue) - (contract keys + engine options)           must be empty

front, before the model list, a swap or a relay:
    if listener is not loopback and no key is set: refuse to start
    if key is set and the request does not carry it: 401, no swap
```

## Files

- engines/radiance/fork (new): packaging edits, README block, compose templates
- tools/bigcherry/release/engine_fork.py: packaging commit, example page, feature page, checks C and D
- tools/bigcherry/release/engine_fork_build.py (RUM70 step 5): `--components-only`
- tools/bigcherry/analysis/radiance_catalog.py: title, summary, example
- tools/bigcherry/analysis/feature_page.py (new) and its tests
- docs/evidence: feature proofs written by RSC49's report
- docs/reference/engines/radiance/FEATURES.md and models/features.md: replaced by the generated page; the patch comparison in the second moves to its own file
- engines/radiance/components/serving: `front` (RSC38), power without write access
- .github/workflows/radiance-image.yml (new)
- docs/reference/build/ENGINE_FORK.md, RELEASES.md

## Validation

Two smallest disproving tests, before the rest:

- **Step 1.** Build the image from a generated branch on ROCm 7.2.4 and compare the kernels with the release bundle. If they differ, the image is a different product from the one we measured, and the cause is found first.
- **Step 2.** Start Flash-Next with helpers in that image with only the rights in the compose file. If it needs full host rights, the plan for the image changes.

Then:

1. Without a card: every library in the image resolves inside it, each example passes `bc-serve`'s config reader, and the image holds no layout, key or host path. The five drift checks each have a test that breaks one thing on purpose.
2. On cards, under the lease: each example starts and answers. A short greedy reply equals that of the installed release with the same settings.
3. Speed with 1 and 8 clients is within the repeat spread of the installed release.
4. The front: a request without the key gets 401 and stops nothing.
5. Power: with `bc-power.yaml` the profile is applied, and is back to stock after `docker compose down`. Without it the config runs at stock and says so.
6. **Clean-machine test, the pass condition.** A script runs the README's commands and nothing else: pull without a login, clone the public fork, copy the compose folder, fill in `.env`, save the example configs from the page, start, wait for health, ask every model of that card setup, stop. The machine has the driver and Docker, but no ROCm and no BigCherry. After a restart of the container the models answer again.
7. **Features in the same test.** RSC49's report runs on the logs of that session. Every feature the examples turn on must read `acted`, or `idle` where nothing called for it; none may read `ignored`. For features no example uses, the page's YAML example is added to a config and started once.
8. From source: `./build.sh` in a fresh clone gives the same set of libraries and programs as the bundle.

Stop rules: kernels differ from the release; the container needs full host rights; a step of the README needs knowledge that is not in it.

## Effort & Risk

Large, but in parts that are useful alone.

Risks:
- **The front is not built yet.** RSC38 has the design, and its swap runs worked, and the one fault they found is fixed and merged. Until it exists the image serves one config for each start.
- **Swaps take a full load**, from about 15 seconds for the 27B to over a minute for Flash-Next. Upstream can keep small models loaded together; users who want that take plain `radiance`.
- **Upstream moves fast.** 2.13.0 appeared one day after 2.12.1. Few and exact edits keep the pin bump small.
- **Public expectations.** An image invites users with other cards and models. The README states what is tested.
- **An honest feature page will show gaps.** Many cells start as "not proven", because RSC49 found few features seen acting. That is wanted: the gaps are RSC49's work list.
- **ROCm 10.1** changes every kernel. It needs the full kernel and speed checks, so it stays separate.
- Building from two places, release bundle and image, can drift. The kernel comparison before each publication catches that.

## Standards

- BigCherry stays the only source; nothing is edited in the fork
- No layout in a release or an image (RSC52)
- No model name or hand-picked size in the engine
- docs/reference/engines/radiance/KERNEL_LIBRARIES.md
- Apache 2.0: changed files are named, NOTICE is kept

## Acceptance Criteria

- The clean-machine test passes with the published image and the public README, Flash-Next with helpers included on a four-card machine.
- The mechanisms upstream users know work in the fork: `docker/build.sh`, `./build.sh`, `docker compose -f FILE up -d`, several models behind one port, `radiance --config`.
- The image's kernels equal those of the release with the same version.
- Each production model has an example in the docs that starts as printed, or the page says why not.
- The fork, the bundle and the image hold no layout and no heat file.
- Every feature of the production recipe is on the feature page with how to turn it on, its models and its proof. Adding a patch or a key without an entry fails in CI.
- A new release publishes its image and its feature page without manual steps.
- A pin bump that breaks a packaging edit fails in CI and names the edit.

## Notes

2026-12-24 (AEDT): created on the owner's direction, as a follow-on of RUM70. Read for it: upstream v2.12.1 `Dockerfile`, `docker/build.sh`, `build.sh`, `docs/DOCKER.md`, `docs/MULTIMODEL.md` and `deploy/compose`. Image tags and sizes from Docker Hub the same day; upstream's own image is 0.52 GB compressed, our runtime bundle 0.28 GB. GitHub's registry allows [10 GB a layer and 10 minutes for an upload](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry). Nothing was built or started.

2026-12-24 (AEDT): created on the owner's direction, as a follow-on of RUM70. Read for it: upstream v2.12.1 `Dockerfile`, `docker/build.sh`, `build.sh`, `docs/DOCKER.md`, `docs/MULTIMODEL.md` and `deploy/compose`. Image tags and sizes from Docker Hub the same day; upstream's own image is 0.52 GB compressed, our runtime bundle 0.28 GB. GitHub's registry allows [10 GB a layer and 10 minutes for an upload](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry). Nothing was built or started.

2026-12-24, later: rewritten after the owner's second direction. The first version started plain `radiance` and left bc-serve to the four-card layout. Now the launcher is the default and RSC38's front gives several models behind one port. Corrected: power profiles do work in a container when the cards' settings folders are mounted writable, as in our agent container; the first version said they do not.

2026-12-24, third direction: layouts are examples in the docs only. The compose folder no longer carries configs, the list of what stays out was made from the planned tree at e977c0a14, and there is no release page or image until the bundle carries no layouts. BigCherry's own repository and its past release bundles are public and do contain the layouts; that is outside this item.

25 December. Private trial inputs confirmed through the lead. Step 1 waits for host or builder access, then bigcherry-4 builds and bigcherry-2 runs the image. The registry, visibility and distribution of converted weights remain undecided.

## Change Log

- 2026-12-23T23:54:46.894053+00:00 (created-by): Created by bigcherry-3
- 2026-12-23T23:54:47.015432+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-24T00:12:31.761245+00:00 (updated-by): Updated: section:title, section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-25T10:28:20.536020+00:00 (updated-by): Updated: section:notes
- 2026-12-25T11:08:26.822608+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:notes
- 2026-12-25T11:11:59.423654+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-28T00:26:05.841791+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:19:25.654875+00:00 (state-transition): State: deferred → pending
- 2026-12-28T11:53:48.048598+00:00 (updated-by): Updated: order=10, priority='P1'
