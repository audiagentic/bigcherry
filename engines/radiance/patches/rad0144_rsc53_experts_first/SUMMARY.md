# Experts first: the KV cache takes what every expert leaves

**Status:** untested
**Plan item:** RSC53

## Summary

The pure rule for the KV cache size of an expert-tiered layout with no stated `kv-cache-tokens`: all experts and the mover's spare slots
first, then the cache takes the rest, as many tokens as the fullest card pages. So far the rule and its table tests only; nothing calls it.
