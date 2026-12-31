# Hy4.1 integrated four-device qualification

ENG39, ENG37 and HY01. The [earlier four-device engine](../2026-12-31-hy41-xtx/README.md)
is the performance control. These results refer to one host at stock power.
The installed release and the production layouts stayed unchanged.

The two final starts improved writing throughput over the clean
reproduction by about 3%, 7% and 10% at one, four and eight clients.
Keep this dedicated profile for testing. Strict key-copy errors,
limited VRAM headroom, the need for fresh admission after a restart
and the absence of release qualification rule out making it a default.

## Target and procedure

Use the [locked build and rollback instructions](../../../tools/lab/hy41/README.md#locked-four-device-target-eng39).
Keep the stock RAM model, trained heat order, 1,024-row prompts, exact
four-part tensor exchange, one million INT8 KV positions, FP8 Engram
tables in RAM and eight slots. Use the stock model with speculation off
after the [seven draft trials](../2026-12-31-hy41-accept/README.md).
The R9700 owns attention. It and two XTXs own 168, 172 and 172 experts
per layer. The 6900 XT takes the cold 34, 39 and 39 respectively.
It runs only expert work inside the same engine. The R9700 pins 80 hot
experts per layer. The three owners prequeue work and combine repeated
routes on the fourth card before returning results.

The lab prefix needs the SDK receipt for its actual ROCm installation.
An initial attempt without it refused to start. The builder now compares
the compiler location and the recorded SDK root where available and
writes a private SDK record. Verify the runtime inventory before startup.
Hold the four cards as a set. For timings also hold the exclusive build
lease. Use fresh session and work directories for each measured start.

Run the scripts below from the lab folder against the isolated service.
Here `out` names an empty result folder. Capture the service logs and
`/sessions?fresh=1` before and after each series.

```sh
for i in 0 1 2; do
    extra=()
    if [ "$i" = 1 ]; then extra=(--held-out); fi
    python3 workload.py prefill --trial "$i" --port 18417 "${extra[@]}" > "$out/pre$i.reply"
done
python3 quality.py "$out/quality.jsonl" --port 18417
python3 draft_probe.py --port 18417 > "$out/draft.jsonl"
python3 free_clients.py "$out"
python3 free_clients.py "$out" --prefill
```

[Rates](rates.tsv) report total input divided by summed prompt time
for the three long requests. For each load, take the median aggregate
tokens/s over [three distinct batches](trials.tsv). The numerator is
input tokens for the one-token requests and generated tokens for the
128-token writing task. Wall time runs from synchronized submission
to the last reply. [Latency](latency.tsv) uses time to first token
and per-request engine decode rates. Each trial requires zero cached
prompt tokens and full-length output. Compare exact output hashes by
prompt within each group. Wording in unconstrained text can diverge
when different requests share a batch.

[Queue samples](waits.tsv) give the last cumulative sample for each
owner. The primary reports its wait on the next publication. Device
and primary measurements overlap and cannot be summed. Early counts
show when the queued receive began polling before work arrived.
[Memory](memory.tsv) records whole-device usage and host availability.
Sample once per second for host and process swap and every two seconds
for VRAM after readiness. A sampled peak can miss a transient allocation.

## Changes tested

| Arm | Launch and queues | Long input | Writing 1 / 4 / 8 |
|---|---|---:|---:|
| helper | Earlier external helpers with host KV off | 969 | 33.57 / 43.76 / 79.79 |
| fourram4 | Previous engine at fe2169775 | 1,828 | 40.10 / 121.26 / 194.76 |
| clean02 | Clean reproduction with the original wrapper | 1,822 | 40.12 / 120.51 / 193.12 |
| direct01 | Native pilot using the same engine and plugins | 1,821 | 35.56 / 103.05 / 159.64 |
| direct12 | Same pilot with the HIP hardware queue limit raised to 12 | 1,434 | 19.35 / 41.52 / 66.55 |
| nativeshort | Native rebuild, profiling off, higher memory hint | 1,819 | 40.12 / 120.59 / 193.67 |
| priorityshort | Same, with decode streams created first | 1,810 | 41.42 / 129.49 / 212.07 |
| lockshort | Final smaller hint and explicit default queue limit | 1,810 | 41.38 / 129.58 / 211.70 |
| lockagain | Independent fresh start of the same build | 1,810 | 41.38 / 129.49 / 211.97 |

The helper row is from the earlier trial with its own runtime and
cache settings. Use it as a system comparison. Use clean02 for the
closer comparison with the same integrated configuration.

The early trials have one launch per setting. A slow launch alone cannot
establish that native admission changed performance. The pilot preserved
all 40 four-token answers from the clean reproduction. Both differed on
five from the earlier fourram4 run. All 20 short checks passed on each.

The immediate path previously created scratch and a stream for each
expert owner even during queued execution. The prompt thread also
created its stream at startup. HIP can reuse hardware queues across
streams [when the limit is reached](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.0/how-to/debugging.html).
Raising the process-wide limit made the queues more likely to be ready
early but raised average waits above a millisecond. Reject that setting.
The new code omits the immediate allocations in queued mode and opens
prompt streams on first use. Decode and prompt scratch stay independent.
The final native front sets the limit to the tested default of four.

Between nativeshort and priorityshort, average primary waits changed
from 74.1 / 2.4 / 76.2 to 6.8 / 2.6 / 40.8 microseconds. One eight-client
sample fell to 175.52 tokens/s between 212.07 and 212.52. The second
XTX accumulated about one second of waiting between calls 18,943 and
19,455. Retain the outlier. Its underlying cause was not isolated.

A 19,470 MiB initial host pool still required a second sizing pass and
raised the measured plan to 21,013 MiB per rank. Restore the original
17,927 MiB hint. The front binds the sealed YAML, model identity,
heat map and device roles. The engine reports a single shared pool.
Changing the layout or substituting another model at the same size
failed before measurement. Each owner passed 1,000 changing-pressure
batches, including checks of the gather and inverse paths.

The final prefix uses the clean native build with the front and expert
plugin rebuilt for the final sources. The other runtime file hashes
were compared to the clean build. The runtime file inventory excludes
the external model and heat symlinks. The model directory, draft plane
and heat checks are documented in the build procedure.

## Repeatability

The final two starts retained the short-prompt advantage at all three
loads. Long prefill came within 1% of the clean reproduction. Average
primary waits fell to 6.4–6.5 microseconds for the R9700 and 2.5–3.6
for the two XTXs. The 6900 XT reached 16,190 MiB used. Minimum available
host RAM exceeded 84 GiB on both starts. There were no observed engine
swap, swap-outs or OOM kills. [Traffic](traffic.tsv) includes the rank
counters and collective bytes. The counter for nonresident assignments
can include routes served on the fourth device. It is not a direct
measure of PCIe traffic from RAM.

The short checks in `quality.py` ignore case. Both starts passed 20/20
by that rule and 18/20 with exact case. The two differences were
Blue and No instead of blue and no. The starts matched each other on
all 40 opening sequences. Exact hashes matched for all three single-client
writing requests across starts, four of twelve at four clients and
zero of twenty-four at eight clients. Exact reproducibility under
concurrent scheduling remains unproven.

## Service recovery

Start the private prefix with its own serve script. Wait for readiness,
check overlap in `/sessions?fresh=1`, then run `tool_probe.py --port 18417`.
On this isolated service only, interrupt the engine child after checking
its executable, parent and process handle. Wait for the supervisor to
exit and confirm the engine has gone. Start again under the same work
root in a new run directory, repeat the probes, then stop normally.

| Trial | Startup | Measuring | Tool answer | Front exit | Recorded state |
|---|---:|---:|---|---:|---|
| Loss of the engine | 117.5 s | 48.5 s | PINE-492 | 1 | failed |
| Restart | 113.3 s | 49.0 s | PINE-492 | 0 | stopped |

Both starts used 19,470 MiB per rank. On restart the live host budget
rejected the stored plan. Recomputing from the stored measurement
would have requested 21,013 MiB, so the front returned to the initial
hint and measured afresh. Keep this cold restart cost in operational
estimates. A restart does not prove persistence of KV across processes.

## Pressure

[Occupancy](occupancy.tsv) samples the device counts and rank-zero
transfer counters from the [pressure runs](pressure.tsv). Each full
run seeds a separate conversation before the cold request. The warm
follow-up changes the end of the prompt and asks for 128 output tokens.
A subsequent return to the seed must show restored tokens, reuse at least
half its prompt and answer correctly. A cache hit alone does not prove
RAM restoration.

On the first fill, `lockfull`, the 67% key was read correctly with no
cached prompt tokens. The 1,048,570-token input took 789.36 seconds.
Six output tokens used the remaining positions. R9700 resident units
fell from a sampled peak of 5,734 to 3,465. Each XTX retained 5,472.
The highest sampled KV occupancy was 8,657 MiB. Host availability
stayed above 83 GiB. The four Engram table pairs occupied about
60.2 GiB of pinned host memory. In the `lockreturn` cold interval
the R9700 reported 1,744 promotions and 3,902 demotions, with 5.50 GiB
of host-to-device traffic. The XTX ranks reported no host-to-device
traffic during that interval. The 6900 XT kept the assigned cold bank.
The placement changed on the attention owner as KV grew. The rank
counters show no additional speculative prefetch or staging bytes. The probe then stopped before sending the warm
request. It checked device occupancy during a transfer to host memory.
The service reported 993,216 tokens on device and a 1,047,552-token
resume point. The updated probe checks for a single sufficient resume
point if device occupancy falls below the needed length. The response
must still prove actual prefix reuse and complete the full generation.

On `lockreturn`, the same key and all 1,048,570 cold input tokens
passed again. The request reached 1,048,576 tokens with output.
The subsequent request reused 1,047,552 of 1,047,769 input tokens,
generated 128 more at 16.71 tokens/s and took 8.68 seconds overall.
The original seed then returned the correct word with 4,096 cached
tokens and 4,080 restored from host. The service reported zero
reclaim waits and zero movement failures before and after the return.
The subsequent tool call chose the requested function and returned
PINE-492. The observed cache allocation was 4 GiB of host KV, plus
96 linear-state snapshot slots of about 17.44 MiB each.

This is one shared pool. A single request can fill it. The [client
groups](clients.tsv) use aggregate budgets of 131,072 and 1,048,576
positions. Eight clients cannot each take a million positions.

Use the full command in the lab instructions with `--position 67` for
`lockreturn`. For `lockrepeat` use `--key MANGO-5682 --position 24`.
For `lockquarter` and `lockhalf`, set the corresponding total size
and position, keep `--warm-tail` and omit `--restore`. The intermediate
runs start without the independent seed. The percentages locate the
key in the generated text before padding.

| Budget | Key position | Cold input tokens/s | Warm reused | Warm generated tokens/s | Seed restored |
|---:|---:|---:|---:|---:|---:|
| 262,144 | 33% | 1,902 | 261,120 | 38.48 | Unseeded |
| 524,288 | 75% | 1,774 | 523,264 | 27.84 | Unseeded |
| 1,048,576 | 67% | 1,329 | 1,047,552 | 16.71 | 4,080 |
| 1,048,576 | 24% | 1,337 | 1,047,552 | 16.69 | 4,080 |

All four runs returned the expected key and completed 128 warm
output tokens. Near-limit generation remains materially slower than
short generation. For example, on `lockreturn` the last reported
average local work on the attention owner was 534 microseconds and
the fourth-card wait was 7.6 microseconds. These are cumulative
route samples. They do not isolate the attention kernel.

## Concurrent answers and response time

The [exact key checks](keys.tsv) require the full string, including
capitalization. All original concurrent cases in `lockgroups`
returned the correct letters and numbers when compared without case,
but only 14 of 24 passed. Four equal requests passed 2/4, four unequal
3/4, eight equal 2/8 and eight unequal 7/8. The first four-client
pilot stopped after the first group when this check failed. It also
passed 2/4. Replaying its four prompts individually on a fresh start
passed 1/4, again with only case changes. This does not establish that
concurrency caused the errors.

For `lockserial`, use the four equal 32,768-position budgets in
`pool_probe.py` and submit their requests one at a time to a fresh
start. For `lockgroups`, run each combination of 4 and 8 clients and
equal and unequal lengths. Use `--total 131072` and collect the output
of every group even when another fails. Each request must have the
specified length and zero cached tokens. Then submit the short
questions in `quality.py` in order with a barrier per group of up to
four or eight. Both scored 20/20 ignoring case and 18/20 with exact case.

Run `python3 tools/lab/radiance/gate_e_load.py 18417` on the same
service. [The workload](gate-e-load.txt) reported zero failures and
4/4 repeat matches. Real tasks gave 40.7 and 200.9 tokens/s with one
and eight clients. All four ongoing replies overlapped a new long
prompt. The new prompt took 5.67 seconds to first token and the
longest gap in ongoing replies was 639 ms. This exercises the release
load generator on a private prefix. The release installer, other
production models and release qualification gate were outside this run.

The separate `lockcopy` launch repeated the four client groups with
`pool_probe.py --verbatim`. This replaced the short instruction with
an explicit request to preserve uppercase letters and digits. The
token budgets, keys and insertion points stayed fixed. All 24 keys
matched if case was ignored and **none** passed exact comparison.
Explicit prompting did not solve this. Keep both arms and the strict
comparison. Do not infer general retrieval fidelity from one key.

## Shared pool at eight clients

On a fresh start, run `pool_probe.py --clients 8 --total 1048576
--unequal --verbatim` with a new output directory. In `lockmany`
four requests used 65,536 positions each and four used 196,608 each.
All eight finished in 555.4 seconds from submission of the longest
request. The engine processed 1,048,528 uncached inputs and 48 output
tokens. The highest sample at five-second intervals was 522,192
positions. The shorter requests freed capacity before the longer
ones finished. Only the single-client tests above demonstrate full
simultaneous occupancy.

One answer matched exactly. Seven returned LEmon in place of LEMON.
Each returned its own four digits. These are seven strict failures,
even though the server satisfied the length and admission checks.

## Rollback and matched comparison

Rechecked the earlier helper executable, worker, layout and heat
hashes and started the previous complete prefix with a clean work
root. In `lockold` the R9700 ran the model, both XTXs and the 6900 XT
ran external experts, and host KV was off. The model, FP8 Engram,
INT8 pool, output budgets and stock power were unchanged. Repeat
`pool_probe.py` with `--ranks 1 --total 131072`. Use four and then
eight equal requests, followed by four with `--unequal --verbatim`.
Run `quality.py` and `tool_probe.py`. The prior service scored 20/20
ignoring case, 18/20 with case and returned PINE-492 from the tool.

[Same requests across configurations](matched.tsv), with elapsed
seconds for the slowest reply. The integrated equal groups came
from `lockgroups` and the unequal group from `lockcopy`. The
integrated runs had intervening request groups. These are single
observations of two systems with different scheduling, execution
and cache policies.

| Request group | Helpers exact | Integrated exact | Helpers seconds | Integrated seconds |
|---|---:|---:|---:|---:|
| Four equal | 4/4 | 2/4 | 135.57 | 67.23 |
| Eight equal | 8/8 | 2/8 | 130.29 | 65.96 |
| Four unequal, explicit | 4/4 | 0/4 | 136.18 | 65.42 |

All sixteen helper answers preserved case. Four integrated answers
did. Both configurations returned the right digits on every request.
The throughput gain coincided with a measurable exact-copy regression.
Keep the older prefix available. These groups alone cannot assign the
regression to a particular kernel or to architectural differences.

### First-token diagnostics

To check whether a six-token cap explains spelling, send eight
independent requests to each configuration with room for 16 tokens.
Use a fresh engine for the integrated profile, and the fallback
after its other checks. Compare the hashes of the actual request
bodies. These serial runs have distinct leading text. The two
instructions therefore differ in both their lead and their closing
question. They test reproducibility across engines and cannot
isolate the causal effect of the instruction.

Run from `tools/lab/hy41` on each service. [Token choices](tokens.tsv)
include the three highest log probabilities at each of the first
two positions. Output is scored after stripping surrounding whitespace.

```python
from capacity import post, prepare
import hashlib
import json

for i, key in enumerate(["LEMON-7120", "LEMON-7121", "MANGO-5682", "PINE-492"]):
    for explicit in [False, True]:
        lead = f"Entry {i}-{int(explicit)}.\n"
        body = prepare(8192, key, 33 + 4*i, 16, port=18417,
                       lead=lead, verbatim=explicit)
        body.update(logprobs=True, top_logprobs=5)
        digest = hashlib.sha256(json.dumps(body).encode()).hexdigest()
        with post(body, port=18417) as response:
            print(json.dumps([key, explicit, digest, json.load(response)]))
```

All eight request hashes matched across `lockold` and `locktokens`.
All prompts were cold and all replies stopped before the 16-token
limit. Helpers returned 8/8 keys exactly and the integrated profile
returned 5/8. Both copied MANGO-5682 and PINE-492 on both instructions.

For the four LEMON requests both configurations first selected
`LE`. The table subtracts the log probability of `mon` from that
of `MON` at the second token. Negative numbers favor the incorrect
spelling.

| Key | Explicit | Helpers | Integrated |
|---|---|---:|---:|
| LEMON-7120 | No | 15.574 | 0.021 |
| LEMON-7120 | Yes | 15.459 | −1.131 |
| LEMON-7121 | No | 15.999 | −0.316 |
| LEMON-7121 | Yes | 15.247 | −1.002 |

The spelling changed at token two with ample output space. A longer
output allowance did not resolve the discrepancy. Four probes on
one word cannot measure overall accuracy.

## XTX library control

Use a new private copy of the final profile. Substitute only
`radiance_home/kernels/libr3d-bc.so` with the pre-grouped XTX library
from the earlier `control` arm. Verify the other 128 runtime files
against the final inventory. Use the same layout, model, heat, stock
power and HIP queue setting. Run the equal four- and eight-client
groups at 131,072 total positions, followed by the same eight serial
probes. This compares library builds. A difference would require
further isolation before attributing it to a single kernel.

In `lockkernel` the old library scored 3/4 and 3/8 in 182.98 and
179.57 seconds, respectively. The grouped library scored 2/4 and
2/8 in 67.23 and 65.96 seconds. Neither reproduced the 12/12 helper
control. Reverting the XTX library alone left the error in place and
roughly tripled the time required. The small sample and differences
in scheduling do not establish a reliable accuracy ranking between
the two integrated builds.

The old library returned 4/8 exact serial answers. It selected `mon`
after `LE` in all four LEMON trials. In table order the log probability
differences were −0.032, −1.445, −0.737 and −1.268. It copied all four
other keys correctly.

## Earlier three-rank engine

Use the original `three` configuration from the fourth-device
comparison with its own engine and architecture. Run the eight serial
requests on a fresh start with no helper and no expert-only device.
This configuration keeps the attention owner, RAM Engram and shared
1M INT8 pool. It uses 512-row prompts, no draft, no host KV tier
and the earlier tensor exchange settings. It can establish whether
the symptom occurs without a fourth GPU. It cannot measure the effect
of just removing that GPU.

The three-card engine (`lockthree`) copied 8/8 keys exactly. Its
four LEMON log probability differences were 15.600, 15.569, 15.898
and 15.669. The response hashes in this comparison are not required
to match. The request hashes and uncached input counts must match.
The fourth card's sampled peak was 16 MiB of background use.

## Prompt batch control

Use two independent copies of the earlier clean integrated build
(`clean02`). Keep its instrumentation, resident queue policy,
1M pool, four-part exchange, overlap, stock model, trained heat and
expert devices. Compare all runtime hashes and change only
`max-num-batched-tokens` in the 512-row layout. Run the same eight
serial probes on fresh starts, first with 512 and then with 1,024.
The launcher on this control predates the native layout lock. Do
not edit a sealed profile to run this experiment.

The 512-row run (`lock512`) passed 4/8, missing all four LEMON
requests. The 1,024-row run (`lock1024`) passed 5/8, matching the
spelling in `locktokens` on every request. Reducing the batch size
alone did not recover the three-card result.

## Connected device with zero assigned routes

With another copy of the same 1,024-row control, change only the
policy file to `queue 0 9999 all+sum`. The earlier launcher rejects
step values over four digits. An initial attempt using a larger
value stopped during measurement. A 9,999 MiB step exceeds even
the filled KV pool on this host. With a zero floor, the loaded
banks should stay unused on all three owners. Check for route
samples and final counters in the logs. This policy also removes the special
pinning of the local experts, so this comparison cannot isolate
pinning from offload.

In `lockzero`, all three channels started with floor zero and step
9,999. The engine emitted no prompt route samples, compared with 57
in `lock1024`. No final route totals were emitted on that shutdown.
The zero assignment follows from the configured width and the KV
bound. There is no independent packet-count measurement of zero.
All eight answers matched exactly. The four log probability differences
were 16.078, 15.935, 16.273 and 15.858.

For `lockbank`, repeat the same experiment with `queue 32 9999 all+sum`.
Keep the same 32 slots per owner per layer on the fourth device in
both cases. Only the active width changes, from zero to 32. No special
pinning is requested in either run. Each start uses its own work root.

All three owners reported prompt routes with the bank active. For
the four LEMON requests, the differences fell from above 15 to
−0.275, −1.967, −1.388 and −1.980. Each answer changed to LEmon.
Both MANGO and both PINE requests still passed. The active bank
therefore scored 4/8 against 8/8 with the same bank idle. Only the
policy file differed in the runtime inventory. Requests were cold and
their hashes matched across all arms.

## Decision

Retain the stream optimization in the private build and keep the
earlier helper prefix available. The spelling regression followed
activation of fourth-device expert routes even without special
pinning. This does not isolate the projections, quantization, routing
or combination of expert contributions. Compare routed rows with
the same experts computed locally before any rollout. Require the
matched keys, independent key families, pressure and recovery checks
to pass on the corrected candidate. Repeat the performance comparison
and qualify the exact release artifact before changing defaults.
