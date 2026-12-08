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

## Matched prequeue-OFF isolation

The separately composed stock recipe with the **same** `qwen4-whole-expert-device-tables` experiment **built successfully**: build-plan ID `a7a639cbe38f4d6805b4780c3c86a38e`, CMake `R3MOE_NATIVE_PREQUEUE=OFF`. Its native helper SHA256 is `4a66f760bf895646565a476a51fb101188ef186b69d3910b84cff7774690a15b`. Its engine binary SHA256 is `4c651bee2a48fcd1a6166f42dbdc29681071f897abe6b47a41254db455010162`; artifact bytes therefore **differ** from the opt-in build, as expected when comparing separately composed build recipes.

A fresh separately leased, **non-timed** control service on port 18418 produced the expected `edd9b2afbddae1ab503b7d3fbf1d25945234d4acd662a99d10685c36d41346e0` owner-map hash and successfully generated **16 tokens from the same 459-token prompt** (`finish=length`, `reasoning_tokens=16`, `completion_tokens=16`). Its service stopped cleanly and the lease was released. This rules out a universal 459-token prompt/model failure in the managed device-table experiment; the prequeue-ON failure is configuration-specific or an interaction with the caller, though isolation does not yet prove the defective function. The control was a functional probe, **not** a throughput or top-20 parity run.

## Final prequeue-ON isolation

One last separately leased, **non-streaming**, 459-token/16-token probe on the prequeue-ON build reproduced the same engine failure. It used the identical verified owner-map SHA256 `edd9b2afbddae1ab503b7d3fbf1d25945234d4acd662a99d10685c36d41346e0`, had the model ready on port 18418, and failed with HTTP **500**:

```text
E rank 1 step 10:
E rank 0 step 10:
E step 10 failed: called in the wrong phase -- the engine cannot continue
I req ... done ... finish=error prompt=459 (cache 0) gen=0 reason=0
W req refused ... -> 500 internal_server_error: the engine failed this request
```

The session was stopped (`stopped`) and the lease released. The matched prequeue-OFF build completed the same prompt non-streaming, so this is **not caused by the streaming/cancel harness**. The smallest actionable next investigation is to trace the `RAD_E_STATE` returned at the first long-prompt scheduler step against the opt-in native prequeue device-table claim/publication and phase handoff. No speculative source fix is made without the failing return site's evidence. **No benchmark was started:** cancellation/reopen qualification failed before timing, and exact chosen-token/top-20 parity was not measured. ENG11 stays experimental/unqualified.

## Subsequent repair and qualification

The helper queue phase error above has been repaired and card-qualified; see [the ENG11 repair and matched ON/OFF measurement](REPAIR.md). The earlier failure records are retained as the original evidence. The matched repaired ON/OFF results pass 512-token output parity; the historical 200.229 tok/s speed is not yet reproduced.
