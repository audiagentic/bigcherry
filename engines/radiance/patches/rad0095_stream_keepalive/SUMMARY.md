# rad0095_stream_keepalive

**Status:** untested
**Plan item:** PING01

## Summary

Starts admitted Anthropic messages before queued/prefill work on an Open model, then sends ping events at the existing scheduler.keepalive interval until content begins. OpenAI streams send SSE keepalive comments.

## Outcome

Experimental, host-tested, not qualified. Production recipes are unchanged; full native build, real client/proxy and model qualification remain outstanding.

## Detail

Long cold prefills can leave admitted Open-model streams silent long enough for clients to abort. Admission and synchronous refusals precede streaming headers, and disconnect cancellation is retained. Native Front behavior while a model is not Open is outside this patch's scope. Local functional fix against Radiance 2.4.1, suitable to offer upstream after qualification.
