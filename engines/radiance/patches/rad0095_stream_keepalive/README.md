# rad0095_stream_keepalive

**Status:** untested
**Plan item:** PING01

## Summary

Extends Radiance 2.4.1's existing scheduler.keepalive mechanism to admitted requests inside open engines. The existing native default is 10 seconds; this patch gives that value one shared name, `RAD_SCHEDULER_KEEPALIVE_MS`, and propagates the configured duration from FleetConfig to every model Config, then Engine and ServerOptions. It introduces no second interval or transport timeout.

```yaml
scheduler:
  keepalive: 10s
```

Ten seconds is the upstream scheduler default, not a protocol-mandated value. It is comfortably below the approximately 300-second silent-client abort reported in the task. YAML continues to require a positive duration. The server's internal zero option disables periodic keepalives for tests/embedders.

## Outcome

Experimental, host-tested, not qualified. Production recipes are unchanged; full native build, real client/proxy and model qualification remain outstanding.

## Detail

### Admission and protocol

`submit_all` still runs before a 200 response exists. Unsupported tool_reference blocks fail in request parsing, and synchronous scheduler context overflow still becomes HTTP 400. Successfully admitted streams emit Anthropic message_start immediately, using the already-tokenized prompt count for input_tokens. Subsequent engine failures use the existing stream error event.

Until the first emitted content, the shared streaming pump sends Anthropic `event: ping` / `data: {"type":"ping"}` frames and OpenAI `: keep-alive` comments. Parser-held initial output remains covered. The existing bounded sink polling, peer-closed checks and on_close cancellation/reap/admission-release lifecycle remain in place. Nonstreaming handlers are unchanged.

Native Front behavior for a model that is not Open remains untouched and outside this patch's scope, including its inherited early-200 refusal and loading-comment semantics. The current managed --config entry runs Fleet/Front even with one model; Front forwards open-model requests directly to their Server. The measured gap is inside that open engine, beyond Front's loading wait. The owning component only admits a custom interval when the compiled runtime declares this new capability; ordinary upstream builds retain their existing explicit fleet-only refusal. This gate has no alternate keepalive implementation.

The [Anthropic protocol](https://platform.claude.com/docs/en/build-with-claude/streaming) allows ping events. The official [Python SDK](https://github.com/anthropics/anthropic-sdk-python/blob/main/src/anthropic/_streaming.py) and [TypeScript SDK](https://github.com/anthropics/anthropic-sdk-typescript/blob/main/src/core/streaming.ts) discard them before message-state processing. Named ping frames match that documented protocol; comments are legal SSE but invisible to compliant event parsers. SDK filtering supports protocol compatibility expectations, but no live Claude Code or proxy test was performed. Its separate byte/event watchdogs still need qualification; repeated pings do not establish an unlimited extension to content-free processing.

### Validation and limits

Select the `stream-keepalive` experiment. Production patch sets are unchanged. New files under upstream tests/ are discovered by its existing CMake glob, so the patch adds `stream_keepalive_test` without a parallel test runner or library.

Package mechanics:

```sh
PYTHONPATH=tools python -m unittest tools.tests.patch.test_rad0095_stream_keepalive -v
PYTHONPATH=tools python -m bigcherry patch-lint --json
PYTHONPATH=tools python -m bigcherry --engine radiance patch-compose-check --experiment stream-keepalive --compile none
```

In an ordinary composed host test build, build and run `stream_keepalive_test` and `server_test`. A dedicated case also drives Front's Open forwarding path and checks its model lease is released when the transport releases the response. The fake scheduler deliberately produces no token while requests are queued/prefilling; a real loopback socket proves headers, message_start and ping arrive before generated content, and client disconnect cancels/reaps/releases. The tests check periodic pings, exact SSE event/JSON agreement and complete event order, known input usage, HTTP 400 refusals over real sockets, engine errors before content, OpenAI comments, nonstreaming responses, disabled intervals and native YAML propagation.

The slice's narrow serial host recipe recompiles the server and config translation units, reusing existing 2.4.1 support archives. It is diagnostic host behavior evidence, not full managed-build, GPU, numerical or performance qualification. The real SchedulerBridge case is outside that mixed-archive recipe: composed support layouts differ from pristine headers. The existing full native-config test additionally hits an unrelated native-variant inspector-coverage assertion for kv-cache-method. The changed setting is checked separately through the real composed native parser/owner. Detailed commands, logs, failures and results are retained in the task report and scratch, as linked in PING01.

### Disposition

Experimental because the applicable qualification verifier and accepted review required by PATCH_SYSTEM.md have not completed. The task forbids production GPU activity and publication. No full deployment or client timeout claim is made from these host checks. Offer the core fix upstream: protocol liveness belongs in the upstream streaming server and should not need a permanent downstream patch.

### Observability

`/metrics` exposes `radiance:stream_keepalive_pings_total{shape="anthropic|openai"}`,
`radiance:stream_keepalive_wait_requests_total{shape}` (once per request with a timed pre-content keepalive; excludes the immediate OpenAI comment), and
`radiance:stream_keepalive_silence_seconds_max`. `/stats` reports aggregate
`stream_keepalive.{pings_sent,waited_requests,longest_silence_ms}`. All reset with
the Server/Metrics instance. The maximum tracks local emission gaps until first
content or termination, including the final gap; it never decreases in that lifetime.
Frames count when returned to the transport, including the initial OpenAI comment.
These are attempted handoffs, not confirmed socket writes or client-visible gaps
behind a proxy. A single completion diagnostic for requests with a timed pre-content keepalive includes
sanitized request ID, ping count, time waiting, longest local gap and end reason.

The loopback throwing-provider regression records an inherited transport limitation:
after a ping, an unexpected provider exception logs an error and ends HTTP 200
chunked transfer normally, without an Anthropic error event or message_stop.
The protocol-agnostic http.cpp catch-all is unchanged; this is not qualified
error framing for a complete Messages stream.

Initial OpenAI comments still count in `pings_total`, including ready-token requests.
An indeterminate transport close is labeled `incomplete_stream`; known engine/end reasons are retained.
