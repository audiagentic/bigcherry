# ENG39 single-owner control and broadcast launch stop

2 January 2027, private lab. [Plan and matrix](../../planning/active/tuning-radiance-engine/ENG39.md).
[Control results](rates.tsv) and [artifact identity](manifest.json). No change to production.

The reviewed engine from bc327d7af ran the private Hy4.1 shared layout
with drafting off. The R9700 kept all attention and one shared 1,048,576-token
INT8 pool. The XTX pair participated in tensor parallelism. Engram was in
RAM. The RX 6900 XT ran 34/39/39 whole experts per layer from the three
ranks, with prequeue and pre-summing. All 3,280 requested owner pins were
reported. Each XTX clock ceiling read back at 2,750 MHz with zero voltage
offset. Both returned to their previous values after a clean server exit.
Neither withdrawn kernel was used.

## Control

The exclusive build and GPU leases covered the control. First check the
signed decode kernel on each XTX. Run the [private probes](../../../tools/lab/hy41/)
against a fresh engine. Retrieve eight keys serially at 8,192 tokens and
four concurrently with equal budgets at 32,762 tokens each. All answers
matched exactly with zero cached input. All 20 quality checks passed.
The pool was allocated at full size. The longest group used 131,048 input
tokens. This leaves full occupancy and long-context restoration untested.

For each concurrency run three trials of free_clients.sample using the
writing prompt (128 generated tokens per client), then repeat with the
weather prompt through the first token. Reject prefix hits or short replies.
Divide total generated or prompt tokens by group wall time. Each cell gives
the median and range in aggregate tokens/s. Writing includes time to first
token. Use the separate longer prompts for engine prefill.

| Clients | Writing | Prompt through first token |
|---:|---:|---:|
| 1 | 40.99 (40.14–41.04) | 1,640 (1,637–1,667) |
| 4 | 127.98 (127.59–127.98) | 1,684 (1,677–1,684) |
| 8 | 205.32 (205.24–206.59) | 1,691 (1,691–1,693) |

Three uncached single-client workload.py prefill trials used 8,584,
7,054 and 8,588 tokens, with the middle prompt held out. Engine prompt
rates were 1,602.04, 1,619.46 and 1,603.14 tokens/s.

The measured host pool setting rose from 17,927 to 19,470 MiB per rank.
The engine then split host pools by actual overflow. The 4 GiB overlap
cache reported capacity for 497,100 tokens. The startup planner reported
9,246,315,328 KV bytes on the R9700 and 98,368 bytes per XTX. The three
ranks reported 3,449/6,888, 5,472/7,052 and 5,472/7,052 resident experts.

## Stop before broadcast timing

The first standalone test loaded the two new exchange libraries through
plain HIP after device selection. It stopped after the three host mailbox
instances were created. The debugger located a host SIGSEGV in
libamdhip64.so.7 via hipLaunchKernel and the hy41_publish device stub in
libexchange.so. No device page fault or reset message was observed.
The GPU lease was released. No model ran with the new exchange.

The four host frames match offsets 0x5e3fe, 0x30f72e, 0x2ba6de and
0x2d258e in the installed HIP library. The first dereferences a module
pointer during kernel lookup. ROCm 7.2.4 can return a null registration
handle for a failed image registration. See [registration](https://github.com/ROCm/rocm-systems/blob/rocm-7.2.4/projects/clr/hipamd/src/hip_platform.cpp#L74-L102)
and [lookup](https://github.com/ROCm/rocm-systems/blob/rocm-7.2.4/projects/clr/hipamd/src/hip_code_object.cpp#L388-L404).
Each library targets one architecture. Radiance's core/device/aql.cpp
handles missing registration handles on mixed hardware. The original
standalone harness lacked that code. This mechanism is plausible. No
handle value was captured, and this does not explain the earlier MoE faults.

The revised standalone check links the engine core and uses its AQL
streams and shared slots. Offline linking verified the five registration,
launch and rendezvous symbols. The native admission fixture passed and
the two lab suites passed 36 tests plus 12 subtests. The new harness
has no hardware result. Do not resume card work without owner approval.
The archived first harness source was reconstructed by removing the two
subsequent diagnostic edits. The stack and launch logs are original.
