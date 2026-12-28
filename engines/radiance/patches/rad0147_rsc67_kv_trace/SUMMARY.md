# rad0147_rsc67_kv_trace

**Status:** untested
**Plan item:** RSC67

## Summary

Records the shape of real KV cache traffic for offline replay: one numbers-only text file per engine start under
`--kv-trace DIR`, stopped at `--kv-trace-max-mib`. Off by default.

## Outcome

No card run yet.

## Detail

The recorder is `components/kv-cache/trace_record.cpp`; this patch adds the two options and one call at arrival, a real
admission, snapshot demand, first token and release. With no `--kv-trace` each call is a null test. Under the scheduler
lock an event is a copy of its ids into a queue bounded in bytes; a writer thread hashes, numbers and writes. A full
queue drops events and counts them. No text, token ids or hashes reach the file.
