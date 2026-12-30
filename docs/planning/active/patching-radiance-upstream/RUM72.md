---
id: RUM72
order: 24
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

**Parked, 30 December 2026.** The owner said to publish nothing new for now, and no container builder is available here. Trigger: either of the two changes. The build script it needs comes from [RUM92](RUM92.md).

Owner, 2026-12-24:

- "I want it to eventually match radiance deployment so we can just mimic what it does."
- "We shouldn't publish our layouts but we should use them as examples in the docs."
- "We can add all our own launching and config if needed - but we should provide similar mechanisms to upstream, not exactly the same is ok. We want all our features available and documented."

So our fork (RUM70) offers the same kinds of mechanism as upstream. Our launcher and our config sections are part of it, not an extra.

| Upstream 2.13.0 | Proposed fork experience |
|---|---|
| Image `stilldeadcode/radiance`, built by `docker/build.sh` from the `Dockerfile` | Our image, from the same two files with small edits. It starts our launcher; `radiance` is in it too |
| `deploy/compose`: one compose file and one `radiance.yaml` for 1, 2 or 4 cards | One compose file for each card setup. It reads the user's own folder of configs; the docs show an example for each model |
| Several models behind one port, loaded on request | The same through `bc-serve front` (RSC38), each model with its own cards, helpers, memory sizes and power profile |
| `./build.sh` from source | A BC mode of the root command builds the engine, our kernel libraries, the helper worker and bc-serve |
| Quick start in the README, one page for each topic | The same, plus a feature page made from our catalogue |

**Done means:**

1. A person with supported cards, the GPU driver and Docker follows the README and gets a working server, with no ROCm and no BigCherry on the machine. This includes Flash-Next with its helper cards.
2. Every feature in our releases can be turned on from the image, and the feature page says how, for which models, and whether it is proven.

This review covers design only. It builds on RUM70 (generated source and build script), RSC52 (layouts outside releases), RSC38 (front) and RSC49 (what really runs).

## Steps

### Gap review against main 802f07fd2 and upstream 2.13.0

| Surface | Available today | Remaining work |
|---|---|---|
| Source | `engine_fork.py` prepends the README and adds `bigcherry/`. Its check C excludes only that directory and the generated README addition. `engine_fork_build.py` builds the engine and production components together. | Keep the existing command. Add a root script option for the BC build that delegates once. Preserve upstream host-only and debug invocations. Check each additional packaging edit explicitly. |
| Runtime | The fork publishes code and tags. Binary copying is off. RSC52 excludes configs and heat from the release (`release_archive.cpp`). | Select matching release inputs privately. Verify the installed tree with the existing installer. A fork build directory alone supplies no release receipt. |
| Container | Upstream uses ROCm 10.1.0-full, a custom LLVM stage and a scratch runtime running radiance as 65532. Its compose examples include tp1, tp2, tp4 and unified-128. | Add BC packaging for the measured ROCm 7.2.4 runtime. Preserve upstream files outside the explicit changes. No Docker, Podman, Buildah, buildctl, Docker socket or configured remote builder found here. |
| Front (step 4 implemented) | `serving/front.cpp` accepts a configs directory, checks access before routing, supports swaps and optional disk cache overflow. `main.cpp` already directs init users to BIGCHERRY_CONFIGS or --configs. | Exercise the same front in the image. Supply a writable run directory and work root, valid model directory, address and key. Check authenticated discovery, rejected swaps, stop and restart. |
| Examples | Users supply layouts separately. `session.cpp` skips learned placement without a seed. Four calibration matches name flashnext-4gpu and one names nemochonk-tp3-xtx. | Supply generated documentation examples, a first-use helper path and a rename test. Check runtime effects before claiming parity. |
| Features (step 6 implemented) | `analysis/feature_page.py` renders the catalogue, model settings and proof records. The fork already links and includes BIGCHERRY_FEATURES.md. | Reuse those checks. Audit coverage of controls in both directions and exercise documented examples. A catalogue entry alone does not prove activation. |

### Delivery order

1. **bigcherry-4 · M** — First check every release ELF against the proposed runtime files in an isolated root, then check the generator. Test exact edits against 2.13, with missing and duplicate anchors. Prepare one private image trial when a builder is available.
2. **bigcherry-2 · M** — Verify install and admission offline. On a runtime host, exercise Flash-Next with a private mounted seed first, then switch to Glimmer. Capture helper activity, shared memory and clean shutdown.
3. **bigcherry-4 · M** — Integrate the tested edits into fork generation and check C. Keep upstream launch available explicitly.
4. **RSC38 owner · L, already counted there** — Use RSC38 as shipped. The remaining test is container access and lifecycle.
5. **bigcherry-4 · M** — Generate compose definitions and example blocks. Prove an unseeded helper start, a learned restart and equivalent settings after renaming every example before documenting that route.
6. **bigcherry-4 · M, feature page delivered by bigcherry-2** — Keep the existing feature generator. Add failing fixtures for uncovered controls and missing runtime evidence.
7. **bigcherry-4 · M** — Build privately in CI. Registry, credentials, visibility and weight distribution require separate decisions.
8. **bigcherry-4 · S** — Validate the quick start with isolated mounts, then repeat the published instructions on a clean host when distribution is approved. Leave ROCm 10.1 to a separate upgrade.

## Detailed Solution & Technical Design

### How our changes get into upstream's files

The proposed generator change adds one more commit, "BigCherry packaging", between our patches and the release commit. It edits upstream's own files, and its source is kept in BigCherry under `engines/radiance/fork/`:

| File in the fork | Edit |
|---|---|
| `Dockerfile` | ROCm version and base image, default GPU targets, unstripped installation, reduced SDK at its recorded path, FFmpeg 6.1 built as upstream builds it and a separate source comparison, start command, our labels |
| `docker/build.sh` | Image name and default GPU targets |
| `build.sh` | An explicit BC mode delegates to `bigcherry/build.sh` instead of building the engine twice |
| `README.md` | A block at the top: what this fork is, that it is not upstream's product, the quick start, the link to the feature page. Upstream's text stays below |
| `deploy/compose/` | Our files beside upstream's |
| `bigcherry/docs/BIGCHERRY_FEATURES.md` (step 6, done), `bigcherry/docs/BIGCHERRY_EXAMPLES.md` | Generate the second alongside the existing feature page |

Each edit names the exact text it replaces and must apply once. If upstream changes that text, the pin bump fails there and not at a user. Check C must reconstruct the expected packaging changes and compare bytes, including the README prefix. Fail on any other path or extra edit within an allowed file. Preserve the existing runtime identity checks.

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

**Access.** RSC38 already checks the key before model discovery and routing. The engine remains on container loopback. Bind the front on the container interface with `--api-key-env`, publish the host port on loopback only and verify that unauthorized requests cannot trigger a swap. Upstream includes BusyBox with /bin/sh and wget, curl and jq. Replace its unauthenticated wget probe with the authenticated curl request below. Supply the header on stdin so the token stays out of process arguments. Require HTTP 200 from /v1/models without loading a model. An unauthenticated request must return 401.

### What bc-serve needs in a container

Our own agent container already runs bc-serve as a normal user, with helpers and power profiles. So the needs are known, though not yet tried in an image this small:

| Need | How the compose file gives it |
|---|---|
| Cards | `/dev/kfd`, `/dev/dri`, the two group ids, as upstream does |
| Work folder: measured plans, saved placement, power records | create `/work` as 65532:65532 in the image before mounting a fresh named volume. Use the same UID and GID in Compose. Check write access on reused volumes before starting |
| Helper mailbox and retained caches | Size `/dev/shm` for peak mailbox use plus the sum of caches to keep in RAM. Allow about 20 GiB for Flash-Next or 78 GiB for the 27B before mailbox space. Docker’s default 64 MiB is insufficient. |
| Pinned memory | `memlock` unlimited, as upstream does |
| Proof of the installed release | use `bc-release install` with the matching archive and tag record, then `bc-release verify` at the final paths |
| Clean stop, so that power is restored and conversations are saved | derive `BC_STOP_GRACE` from `Timing::stop_total` in `session_limits.h` plus measured cache save time and shutdown margin. Defaults allow 180 s plus 120 s per helper process before the save. Upstream’s 60 s would interrupt teardown |
| Power profiles | an optional second file, `bc-power.yaml`. It mounts only the settings folders of the cards as writable |

Set `BC_SHM_SIZE` from the desired retention set. Disk overflow is slower and needs room in `/work` for two copies during a save. Check free space before a swap. Compose down destroys the container’s shared memory. Only persisted files on a retained volume survive.

Power stays optional because it needs work on the host: the settings must be enabled in the driver and writable for the container's user. Without the second file omit `--allow-power-apply` and request stock power. bc-serve must then say so in one line and go on, also when the config names a profile. Step 2 checks what it does today.

### Kernels

| Card | Our libraries | Upstream's image has kernels for it |
|---|---|---|
| RX 7900 XTX, gfx1100 | libr3d-bc, libgeneric_gfx11, libr3d, spechub_gfx11, libexchange_gfx11 for TP | yes, generic RDNA3 |
| R9700, gfx1201 | libr4d-bc, libr4d, libgeneric, spechub, libexchange for TP | yes |
| RX 6900 XT, gfx1030 | libr2d-bc, libr2d; helper only | no |

Use `archs.yaml` to check provider order and the helper mailbox libraries by role. The first image targets these three chips, like our releases. Our component copies of libr3d and libr2d have the same file names as upstream's. The build must install one of each, and a test checks which.

Other RDNA3 and RDNA4 cards could use upstream's kernels without ours. That is not promised, because we cannot test it.

### Runtime files

The 2.13 Dockerfile runs `strip --strip-unneeded` over the ELF set. Finish stripping unrelated files first, then copy the installed release byte for byte, preserving paths, modes and receipts. Verify it again in the final filesystem. Never regenerate hashes to hide a change.

- The unpacked 2130.1.0 engine has RUNPATH `/opt/rocm-7.2.4/lib`. Read `rocm_root` from each selected release and retain the required SDK libraries, symlinks and `.info/version` there. Point ROCM_PATH and HIP_PATH to the same root for `sdk_check.cpp`. A flat library directory alone fails this check.
- Its direct dependencies include `libavformat.so.60`, `libavcodec.so.60`, `libavutil.so.58`, `libswscale.so.7` and `libswresample.so.4`. The release omits them. Build FFmpeg 6.1 in upstream’s `ffmpeg` stage with upstream’s configure line (LGPL, no GPL codecs; Ubuntu’s packages bring x264, x265 and xvid), carry its libraries and licence entries, and check all five names. Upstream’s FFmpeg 8.1.3 has different sonames.
- Use 2130.1.0 for the dependency example only. Recheck the selected release and exclude historical bundles carrying layouts from the image.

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
| `bc-2xtx.yaml` | two XTX | Qwen4 (production Glimmer also needs the R9700) |
| `bc-2xtx-r9700.yaml` | two XTX, R9700 | 27B, NemoChonk, Glimmer, Qwen4 |
| `bc-4gpu.yaml` | two XTX, R9700, RX 6900 XT | all five, Flash-Next with helpers |
| `bc-power.yaml` | added to any of them | power profiles |

They follow upstream's service definition: loopback address, API key, no extra rights, read-only models folder, health check, the same names in `.env`. They mount an empty `configs` folder that the user fills. The front picks the cards by type, so a two-card model gets the two XTX in every file.

### Example configs are documentation, not files

Owner, 2026-12-24: our layouts are not published, but the docs use them as examples.

- The fork, its runtime bundle and the image hold no layout and no heat file.
- One page, `bigcherry/docs/BIGCHERRY_EXAMPLES.md`, shows a complete config for each production model as a text block, with a line on what each setting is for. The user copies the block into the `configs` folder and owns it from then on.
- The generator writes the blocks from the production layouts at the release commit, so they are never typed twice. Comments about our own runs and machines are left out.
- A changed layout makes no release. The page follows with the next release.
- `bc-serve init` accepts `--configs` or `BIGCHERRY_CONFIGS`. Link its missing-folder guidance to the example page.

**Flash-Next needs one change first.** Today bc-serve refuses helpers without a heat file, which says which experts are used most. Users will not have ours. So with `learned-placement` on and no heat file, the first start must place the experts in plain order and record their use, and the next start uses that record. The recording and the ranking exist; only the first start is missing. The first session is slower. Step 5 measures by how much, and the page says so.

**Five calibration rows depend on layout names.** Embed the two objective-specific KV floors, host tier target and helper tail fraction for `flashnext-4gpu`. For `nemochonk-tp3-xtx` carry `calibration.checkpoint_share: resumable`. The recorded case retained 478 snapshots versus 48 without it, with cold returns costing 13.5 s. Use `x-bigcherry.calibration` without a layout matcher, preserving objective filters. Resolve every example under its original name and a fresh name on identical hardware facts. Compare effective budgets, placement and snapshot counts against the production layout. Block the example on any unexplained difference.

### What stays out of the fork

| Left out | Why |
|---|---|
| `layouts/radiance/production`, `layouts/radiance/test`, `layouts/radiance/heat` | layouts and heat files |
| `serving/release_testdata` | the test archive holds copies of two layouts |
| `serving/golden/rsc02_resource_parity.json`, `live_policy_derive.golden` | results computed from our layouts |
| `tools/tests/fixtures/calibration` | measurements of our four-card layout |

Run fixture-dependent tests in the full BigCherry checkout. The fork builder sets BUILD_TESTING=OFF. `calibration.yaml`, `archs.yaml` and `helper_profile.yaml` stay: the launcher needs them, and they hold no layout. Layout names in comments, test sources and patch notes stay too.

A check refuses the publication if a file in the tree is a layout, wherever it lies: a YAML with both `models` and `cards` or `x-bigcherry`, a heat file, or an archive holding either. The example page is the only exception.

RSC52 removed layouts and heat from the bundle. Keep the same exclusion in the image, including intermediate layers that are distributed. RUM70 code and tag publication does not authorize image or binary publication.

### Feature page

The feature page is generated today. Verify the following contract against the rendered fork on each release. Check that each feature has a title, a short explanation and a YAML example.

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
| no recorded test yet | no proof record |
| not proven | the latest record does not establish activation |
| not supported | the model's code does not read the setting, or kernels are missing |
| does not apply | RSC49's reasons, such as a dense model |

A proof names its release. After a pin bump it stays, with that older release shown, until a new run replaces it.

**Required failure fixtures for the coverage audit**

1. a patch or component of the production recipe that belongs to no feature;
2. a key we add, under `x-bigcherry` or in the engine, that belongs to no feature;
3. a key in the catalogue that neither the launcher nor the engine knows;
4. an example that `bc-serve explain` or the config reader refuses;
5. a committed page that differs from the generated one.

Diagnostic and experimental entries go into a separate short list: what they are for, and that they are in the source but not in the image. Proposals are left out.

### Building and publishing

After distribution approval a workflow in BigCherry builds the image from the public tag, after RUM70 has pushed it, and publishes it. Before publishing it checks that the kernels equal those of the release bundle (`kernel_code_compare`), that the host tests pass, and that no file in the image contains private text.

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
3. Under the GPU lease, bigcherry-2 starts Flash-Next with helpers first, then Glimmer. Check health, a known answer, effective ranks and helper activity, stop and restart. Record failure logs and verify clean teardown before changing models. Use the existing front to exercise a real swap. The public clean-machine test still requires the full README flow.

Open publication and infrastructure decisions follow. No registry push, weight upload or public visibility change is part of this trial.

| Decision | Recommendation |
|---|---|
| Where the image is published | GitHub's registry, `ghcr.io`, beside the source. CI can publish there without a new key; the owner makes the package public once. Docker Hub is where upstream is, but needs an account and a token in CI |
| Whether converted model files are published, and where | Decide for each model; licences differ |
| Where the image is built, if GitHub's runners are too small | After step 1 |
| A second machine for the clean test | Use one if available. It must have two XTX and an R9700 to cover all but Flash-Next. Otherwise this host with an empty folder and only Docker |

## Code Samples & Guidance

Proposed private path. The source check and image installation use the same release identity. Keep a locally compiled tree out of the installed prefix.

```text
build(release):
    resolve matching fork tag, record, archive and SDK
    check all dynamic release ELFs in the isolated runtime root before building
    run bigcherry/build.sh --rocm "$ROCM_PATH" --out "$out" --targets gfx1201
    compare staged runtime programs and per-card device functions with the archive
    fail on an unexplained difference or a missing provider
    in a build stage with the final installation paths:
        bc-release install --tag TAG --record FILE --archive FILE --root DIR --sdk SDK
        bc-release verify --root DIR --sdk SDK
    strip only unrelated files before copying the installed release unchanged
    stage the reduced versioned SDK, FFmpeg 6 dependencies and notices
    create /work owned by 65532:65532 in the runtime root
    verify offline in the final filesystem, then check ownership as uid 65532
    set entrypoint to bc-serve front and keep radiance available

generate(tag):
    apply managed engine changes
    derive exact packaging edits from the pinned files
    reject missing or repeated anchors
    generate bigcherry/ and both documentation pages
    check C against independently reconstructed file contents
    check D for layouts, seeds and nested archives outside the documentation examples
```

Use the release target for comparison. The standalone build otherwise includes extra architectures. Never create a receipt for locally substituted bytes. If a release archive cannot be supplied, report the missing input before building an image that claims that release.

```yaml
# Proposed service fragment. Supply FRONT_KEY at runtime and prepare writable volumes for uid 65532.
services:
  radiance:
    image: ${RADIANCE_IMAGE}
    init: true
    user: "65532:65532"
    devices: ["/dev/kfd:/dev/kfd", "/dev/dri:/dev/dri"]
    group_add: ["${RENDER_GID:?set RENDER_GID}", "${VIDEO_GID:?set VIDEO_GID}"]
    ulimits: {memlock: -1}
    cap_drop: [ALL]
    security_opt:
      - "no-new-privileges:true"
      - "seccomp=${RADIANCE_SECCOMP:-./seccomp-radiance.json}"
    environment: [FRONT_KEY]
    stop_grace_period: "${BC_STOP_GRACE:?set shutdown budget}"
    healthcheck:
      test:
        - CMD-SHELL
        - >-
          printf 'Authorization: Bearer %s\n' "$${FRONT_KEY}" |
          curl -fsS -H @- -o /dev/null http://127.0.0.1:8080/v1/models
    ports: ["127.0.0.1:8080:8080"]
    command: [--configs, /configs, --model-root, /models, --work-root, /work,
              --run-dir, /work/run, --host, "0.0.0.0", --port, "8080",
              --api-key-env, FRONT_KEY, --keep-cache-overflow, disk]
    shm_size: "${BC_SHM_SIZE:?size mailbox and retained caches}"
    volumes:
      - ${RADIANCE_MODELS}:/models:ro
      - ./configs:/configs:ro
      - bc-work:/work
volumes:
  bc-work: {}
```

```text
first helper start:
    if an explicit seed exists: validate its form and contents as today
    if a named seed is missing or invalid: report the error
    if no seed is named:
        require learned placement, writable work root and enabled histogram
        derive a deterministic neutral order for the model's experts
        use the existing ranker with stored counts and that order for unseen experts
    persist observations after a clean session only
    test second start, interrupted first start and isolation between models
```

## Files

- `tools/bigcherry/release/engine_fork.py`, `engine_fork_build.py` and fork tests. Proposed packaging templates under `engines/radiance/fork/`.
- `engines/radiance/components/serving/` for the helper bootstrap, front integration tests and install verification.
- `tools/bigcherry/analysis/feature_page.py`, `radiance_catalog.py`, `docs/reference/engines/radiance/BIGCHERRY_FEATURES.md` and feature proofs.
- Update `docs/reference/build/ENGINE_FORK.md`, the serving README, generated fork README, compose guide and example page. Add CI publication only after approval.

## Validation

First, without a builder or GPU, unpack the selected release into an empty staging root. Supply only the proposed loader, SDK and runtime dependencies. Inventory every ELF by header, including plugins and helpers. For each dynamically linked object run `chroot "$root" /lib64/ld-linux-x86-64.so.2 --list "/$file"` inside that root with a clean environment. Account separately for static objects and device code. Save the resolved paths. Fail on a missing library, an unplanned provider or a dependency on a host mount. Remove one required FFmpeg soname in a disposable copy to prove the check fails. Verify the SDK version and unmodified release hashes separately. This check cannot establish GPU activation.

Then run the fork generator against the pin with no GPU. Reject duplicate and missing edit anchors, unexpected edits to allowed files, leaked layouts or heat, invalid examples and references to absent runtime tools. Validate the rendered compose command against the front parser. A missing key on a non-loopback bind must fail before model selection.

Then, on a builder:

- **Step 1.** Build the image from a generated branch on ROCm 7.2.4 and compare the kernels with the release bundle. If they differ, the image is a different product from the one we measured, and the cause is found first.
- **Step 2.** Start Flash-Next with helpers in that image with only the rights in the compose file. If it needs full host rights, the plan for the image changes.

Then:

1. Without a card: every library in the image resolves inside it, each example passes `bc-serve`'s config reader, and the image holds no layout, key or host path. The five drift checks each have a test that breaks one thing on purpose.
2. On cards, under the lease: each example starts and answers. A short greedy reply equals that of the installed release with the same settings.
3. Speed with 1 and 8 clients is within the repeat spread of the installed release.
4. The authenticated health check succeeds before model load. An unauthenticated request gets 401 and stops nothing. Test a swap with RAM retention and disk overflow. Time the save and verify clean shutdown inside the configured grace period.
5. Power: with `bc-power.yaml` the profile is applied, and is back to stock after `docker compose down`. Without it the config runs at stock and says so.
6. **Clean-machine test, the pass condition.** A script runs the README's commands and nothing else: pull without a login, clone the public fork, copy the compose folder, fill in `.env`, save the example configs from the page, start, wait for health, ask every model of that card setup, stop. The machine has the driver and Docker, but no ROCm and no BigCherry. After a restart of the container the models answer again.
7. **Features in the same test.** RSC49's report runs on the logs of that session. Every feature the examples turn on must read `acted`, or `idle` where nothing called for it; none may read `ignored`. For features no example uses, the page's YAML example is added to a config and started once.
8. Compare the release-target source build with the bundle. Check the broader standalone target list separately and exercise the plain upstream build path.

Stop rules: kernels differ from the release; the container needs full host rights; a step of the README needs knowledge that is not in it.

## Effort & Risk

Large, but in parts that are useful alone.

Risks:
- The front needs writable storage, sufficient shared memory and time to stop the child. Validate these with the runtime UID before a model start.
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
- The mechanisms upstream users know work in the fork: `docker/build.sh`, the documented BC mode of `./build.sh`, `docker compose -f FILE up -d`, several models behind one port, `radiance --config`.
- The image's kernels equal those of the release with the same version.
- Each production model has an example in the docs that starts as printed, or the page says why not.
- The fork, the bundle and the image hold no layout and no heat file.
- Every feature of the production recipe is on the feature page with how to turn it on, its models and its proof. Adding a patch or a key without an entry fails in CI.
- A new release publishes its image and its feature page without manual steps.
- A pin bump that breaks a packaging edit fails in CI and names the edit.

## Notes

2026-12-24 (AEDT): created on the owner's direction, as a follow-on of RUM70. Read for it: upstream v2.12.1 `Dockerfile`, `docker/build.sh`, `build.sh`, `docs/DOCKER.md`, `docs/MULTIMODEL.md` and `deploy/compose`. Image tags and sizes from Docker Hub the same day; upstream's own image is 0.52 GB compressed, our runtime bundle 0.28 GB. GitHub's registry allows [10 GB a layer and 10 minutes for an upload](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry). Nothing was built or started.

2026-12-24, later: rewritten after the owner's second direction. The first version started plain `radiance` and left bc-serve to the four-card layout. Now the launcher is the default and RSC38's front gives several models behind one port. Corrected: power profiles do work in a container when the cards' settings folders are mounted writable, as in our agent container; the first version said they do not.

2026-12-24, third direction: layouts are examples in the docs only. The compose folder no longer carries configs, the list of what stays out was made from the planned tree at e977c0a14, and there is no release page or image until the bundle carries no layouts. BigCherry's own repository and its past release bundles are public and do contain the layouts; that is outside this item.

25 December. Private trial inputs confirmed through the lead. Step 1 waits for host or builder access, then bigcherry-4 builds and bigcherry-2 runs the image. The registry, visibility and distribution of converted weights remain undecided.

**Step 1 loader check, 29 December 2026** (release 2130.8.0, card-free, `tools/lab/radiance/image-loader-check.py`): Ubuntu base 24.04.5 plus the runtime packages, the release at /opt/radiance and a reduced SDK at /opt/rocm-7.2.4, resolved by the image's own loader.

- All 96 ELF files load (release, curl, jq, comgr), with every symbol bound. 99 symbols that 72 plugins do not link are taken from the loading program, and a release program exports each of them. `radiance`, `bc-serve`, `curl` and `jq` start.
- The check fails on: a removed `libavutil.so.58`, a missing symbol version, an undefined symbol, a dependency by absolute path outside the root, and a root that already holds a release.
- Packages needed beyond the base: `libavformat60 libavcodec60 libavutil58 libswscale7 libswresample4 curl jq libelf1t64 libdrm-amdgpu1` and their dependencies (115 packages). `libelf1t64` and `libdrm-amdgpu1` were not in the plan.
- SDK part: `libamdhip64`, `libhsa-runtime64`, `librocprofiler-register`, `libamd_comgr` and `.info/version`, 183 MiB. The RUNPATH finds them; no search path setting is needed. Release 571 MiB, system libraries 168 MiB.
- The release needs at most GLIBC 2.38; Ubuntu 24.04 has 2.39.
- **Licences:** Ubuntu's `libavcodec60` links `libx264`, `libx265` and `libxvidcore` (GPL-2+), so an image with it carries GPL codecs. **Decided 29 December (lead):** follow upstream and build FFmpeg 6.1 LGPL with upstream's configure line (same sonames), no GPL codecs; this replaces the Ubuntu FFmpeg packages in the design. Upstream's image builds 8.1.3; ours needs 6.1.x because the release links the 6.1 sonames (60/60/58/7/4). Before the generator: check that every name on the configure line exists in 6.1.x (configure only warns for some), pin the newest 6.1.x by checksum, add `libdav1d7 libwebp7 libopenh264-7`, ship the LGPL text, configure line and source link as upstream does, drop Ubuntu's `libav*` from the package list, and rerun the loader check. Whether the image may be public stays the owner's decision.
- **Rerun with FFmpeg 6.1.7** (newest 6.1.x, release signature checked), built from upstream's configure line against an Ubuntu 24.04 sysroot: every name on the line is enabled, the licence is LGPL 2.1+, the five sonames match, and all 96 files load. Without Ubuntu's FFmpeg the image also needs `libnuma1` and `libgomp1` named (kernels and quantiser), which it had been pulling in. Packages beyond the base now: `curl jq ca-certificates libelf1t64 libdrm-amdgpu1 libnuma1 libgomp1 libdav1d7 libwebp7 libopenh264-7 zlib1g`.
- **Packaging edits written** (29 December): `engines/radiance/fork/packaging.toml` and `engine_fork_packaging.py`, tested against 2.13.0 (`ENGINE_FORK.md`). The release's own `bc-release install` and `verify` pass from the archive on ROCm 7.2.4. Not built: no builder, so the image stages, the rocm base image's paths and the chroot checks are untried. Fork generation applies them only with `engine-fork generate --packaging` (step 3, with check C); `reconcile` publishes without them, and turning that on is a separate decision. Still open before publishing: one real image build, started as user 65532. `verify` and the start check now open the release lock read-only when read-write is refused; the lock is now created 0644. The image needs `chmod 0666` until the release it installs has this (the old code opens read-write); after that no `chmod`.
- Not shown: the SDK came from the development container, not the rocm base image; libraries opened at run time are only listed (the unresolved names are optional: GL interop, profiler, SPIR-V, unversioned names); nothing ran on a card.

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
- 2026-12-28T13:18:16.340619+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria
- 2026-12-28T13:18:40.499548+00:00 (updated-by): Updated: section:description, section:detailed_solution
- 2026-12-28T13:19:03.248549+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-28T13:23:08.614510+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:code_samples, section:validation
- 2026-12-28T13:23:22.594415+00:00 (updated-by): Updated: section:code_samples

## Reviews

- RV9881
- RV9882
- 2026-12-28T15:11:24.371255+00:00 (updated-by): Updated: section:notes
- 2026-12-28T23:40:35.711626+00:00 (updated-by): Updated: order=3
- 2026-12-29T10:24:20.962351+00:00 (updated-by): Updated: order=6
