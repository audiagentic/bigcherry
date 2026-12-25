# Which serving features ran on which layout

Source for the coverage tables in [RSC49](../../planning/completed/run-serving-configuration/RSC49.md). No cards were used. The figures
were read from the logs of starts made for other work between 20 and 24 December 2026.

[starts.tsv](starts.tsv) has one row a shipped layout. How each column was read:

| Column | Read from |
|---|---|
| Settings (kv dtype, tier, slots, resume, interleave, draft) | The resolved settings the engine prints at the newest start that prints them. A setting it does not print has the engine's default |
| Pipelined prefill ran | Starts whose log has the line the model code prints at its first pipelined step |
| Expert promotions, demotions | The placement engine's closing line, the highest of all starts. Filling free slots after a start counts as a promotion |
| Helper requests served | The helpers' closing lines, added over the helpers of one start, the highest of all starts |
| Stale drafter snapshot warnings | Starts whose log has the engine's warning that a snapshot was not committed for the drafter |

Limits:

- Some starts were test arms with another cache size, session length or library. Placement counts depend on that: the Qwen4 IQ8R
  counts come from arms with a larger cache than the shipped one, where not all experts fit.
- 0 pipelined starts can mean that no prompt was long enough. For Flash-Next, Qwen4 and NemoChonk the code settles it (RSC49).
- A RAM cache size shows that the tier was set up, not that a conversation came back from it.
