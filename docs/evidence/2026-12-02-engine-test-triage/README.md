# Engine host tests on the composed experimental build, and a deep-schema crash check

Date 2026-12-02. A composed host-only Radiance build (no card, `RAD_WITH_HIP=OFF`, `RAD_WITH_FFMPEG=OFF`) with the
experiment.tier-offload patch set failed three native tests. Each was run on three sources to see whose fault it is: the
pristine pinned upstream (2.4.1, no managed patches), the production serving-core set, and the experimental set.

| Test | Pristine 2.4.1 | Production set | Experimental set | Cause |
|---|---|---|---|---|
| `config_test` (`every_listed_option_parses_and_is_reported_as_given`) | pass | pass | failed, now fixed | ours: rad0082 adds `--kv-cache-method` without a legal value in the test's option list; fixed inside rad0082 (#2027), 3,692 checks pass |
| `chat_test` (`a_schema_nested_past_the_limit_is_refused_before_it_is_rendered`) | SIGSEGV | SIGSEGV | SIGSEGV | upstream: see below |
| `convert_test` (five assertions) | fail | fail | fail | upstream test-build issues: see below |

## chat_test

The test builds a 20,000-level nested tool schema, the engine correctly refuses it (the 512-level converter limit), and the
process then overflows an 8 MiB stack destroying the deeply nested `rad::Json` (recursive destructor). The same binary passes with
a 128 MiB stack. Raising the stack is a workaround, not a fix; upstream should make the cleanup iterative or bound the value before
it is built.

Can a client request reach it? Checked from source and with a host test that drives the real request handlers on a thread with the
server's actual stack (measured 8,388,608 bytes): every ordinary request body goes through the bounded parser (1,024 levels,
refused with HTTP 400 before the tree is built), the schema converter and the grammar entry have their own 512-level limit, and
JSON held inside tool-call argument strings is bounded at 1,024. The test sends 20,000-level bodies in each request field, tools,
response format, message content and JSON-in-string fields (all HTTP 400), a 1,010-level array (allowed, copies and destroys safely)
and 600-level schemas through the real template and grammar code (refused, no crash): 20 checks pass. Not reachable through the
audited request paths; no patch. The generic `Json::parse` has no depth bound for internal callers (configuration, plugin and
proxied-server data): a defense-in-depth audit, not an exploit.

## convert_test

- Four Inkling2 assertions: the focused test build does not build the `inkling2` architecture plugin because `RAD_E2E_DEPS`
  (`tests/CMakeLists.txt`) omits it; building just that plugin makes the case pass (14 checks).
- One `vision tower:` assertion: the build was configured without the media decoder, so the engine reports it did not load the
  tower; the test assumes a media-enabled build.

Both are upstream test configuration, recorded here with their reproduction; nothing was patched.
