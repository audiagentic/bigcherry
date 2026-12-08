# ENG11 managed Qwen4 DFlash2 depth-3 baseline — 2026-12-09

## Scope and source

Test worktree: `node/eng11-gpu-baseline`, base commit `5537da9ef` (current main at test start). This is an opt-in experiment, not a new production default. The historical control is [the Qwen4 drafter screen](../2026-12-08-qwen4-drafter-screen/README.md), where one 459-input-token/512-output-token depth-3 run reported **200.229 engine pure-decode tokens/s**, **13.1974 ms/decode step**, **193 decode steps**, **579 proposals / 317 accepts** and **zero mixed steps**. These are historical targets, not measurements of this rebuild.

The managed recipe pair uses the **same** `qwen4-whole-expert-device-tables` source experiment:

- Prequeue on: `bigcherry build --lane radiance:qwen4-native-prequeue:linux-radiance --experiment qwen4-whole-expert-device-tables` (`R3MOE_NATIVE_PREQUEUE=ON`).
- Prequeue off: `bigcherry build --lane radiance:stock:linux-radiance --experiment qwen4-whole-expert-device-tables` (`R3MOE_NATIVE_PREQUEUE=OFF`).

Both builds use the configured ROCm 7.2 SDK, the project's pinned sources and a local FFmpeg 6 development prefix. The first configure failed with `RAD_WITH_FFMPEG=ON but libavformat/libavcodec/libavutil/libswscale/libswresample were not found.`; supplying the installed FFmpeg prefix through `CMAKE_PREFIX_PATH` and `PKG_CONFIG_PATH` resolved that local environment error without a source change.

## Inputs and preflight

- Model, relative to the model root: `qwen4-35B-A3B/rad/qwen4-35b-a3b-iq8r-df2.rad`; original U2/F16/U8 group-128 DFlash2 head.
- The historical measured heat input `layer-cold-control.heat` is present and SHA256 **`c7bd580a7a17e85e638015d5d1095352b499716b3e1178ebde14db5600f6d8cf`**, exactly the recorded baseline value.
- Expected owner-map SHA256 **`edd9b2afbddae1ab503b7d3fbf1d25945234d4acd662a99d10685c36d41346e0`**, 336 helper-owned experts, split `128,128`, helper budget 1024 MiB, host pool 45056 MiB, small-lane rows 16, histogram disabled, depth 3, context 8192.
- Generated all four fresh card-free comparison arms with `prepare_arms.py`; the generator checked the historical heat SHA256. Any live arm is rewritten from the generated port to the permitted 18400–18419 range.
- Native prequeue C++17 contract compiled with `-Werror -DNDEBUG` and ran successfully (exit 0). Seven focused Python tests passed. CMake cache entries confirm the intended ON/OFF build flags.
- The historical 512-token chosen-ID and numeric top-20 logprob reference was located; an exact parity comparison must not be claimed without a successful leased GPU run.

## Qualification gates

The GPU sequence is **first** cancel a real in-flight streaming decode, verify a post-cancel request, shut down and reopen the managed native service and verify another request; **then** perform a clean, single-stream depth-3 timing/quality capture with prequeue on and a matched capture with prequeue off, using separate exclusive GPU leases. Each hardware session must retain its observed owner map, helper activation, process-stop status, 459/512 token counts, zero mixed steps, 512 chosen IDs and top-20 distributions. The engine pure-decode counter, wall throughput and output parity are separate gates.

No claim of successful GPU cancellation, throughput reproduction or output equivalence may be made from the card-free work above.

## First managed GPU result

The prequeue-ON composition **built successfully** with build-plan ID `4627ca00c62a45d516ea2ec581dd97a6`. Artifact SHA256 receipts:

| Artifact | SHA256 |
| --- | --- |
| `bin/radiance` | `44cae7cf77c5ac2d5f63132d2c6eda59cb89b0a6ef181dcec34fdfc0acc71554` |
| `radiance_home/helpers/r3_moe_worker` | `d4825b2b6d73cf6ef57ca24a683a6c69c117b504f6200f465f08495b79248edf` |
| `radiance_home/kernels/libr3d-bc.so` | `cf664034be05aec5e1a718b15fc606f1061bd283c4dea1afa2e23c66d0829134` |
| `radiance_home/bin/bc-serve` | `3ebe06d134529f2bd274d455fac74b105fb5393d375975f4ae1514e6d5c6776c` |

The leased native startup reached model-ready and the helper reported `native prequeue lane 0 rows 16 entries 1024 epoch 1`, likewise lane 1, plus `native prequeue static tables 692232 device bytes`. The first attempt could not bind occupied port 18410, then shut down; it supplied no benchmark data. Subsequent fresh services on ports 18414 and 18416 reached model-ready and cleanly stopped (`bc-serve stop`: `stopped`). A short startup request with 5 prompt tokens and 24 generated tokens succeeded (161.0 tokens/s for that small request, **not** the target performance measure). The following actual 459-token depth-3 stream failed before generating any token:

```text
E rank 1 step 10:
E rank 0 step 10:
E step 10 failed: called in the wrong phase -- the engine cannot continue
I req ... done ... finish=error prompt=459 (cache 0) gen=0 reason=0
E model qwen4: stopping: the step loop failed with called in the wrong phase
```

The scratch lifecycle harness then raised `RuntimeError: no streamed chunk to cancel`, correctly refusing to count the failed request as cancellation coverage. Thus **cancel/drain/reopen and the 200.229 tokens/s reproduction remain unqualified**. The root cause of `RAD_E_STATE` is unproven; compare the same workload with the prequeue-OFF managed build before attributing the error to the new prequeue caller. No timing throughput or logprob parity is claimed from this failed stream. The exclusive GPU leases were automatically released at stage exit.
