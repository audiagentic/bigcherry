# rad0122_muse_channel_parser

**Status:** validated
**Plan item:** GLM02

## Summary

Upstream's Muse Glimmer 1.5 reply parser (pull request 1433, reply-parser hunks only), ahead of the release that carries it. At 2.11.0, when a reply holds two tool calls, the channel framing between them reaches `content`.

## Outcome

Seen on the cards at 2.11.0: 3 of 3 two-call replies leaked framing into `content` and one also duplicated a call. With the patch (two XTX, 2026-12-21): all six tool-call requests pass, none leak.

## Detail

- Changes `core/text/chatparse.cpp` and its tests only. The pull request's jinja, vision, video and libr4d kernel changes are not carried.
- Retire at the first release that contains pull request 1433.
