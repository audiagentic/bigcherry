# Efficient power profile as the default: 27B cost

Owner decision 2026-12-10: the `efficient` power profile is the default (applied at start, restored at stop). It is
set in the work-root power profile file, so every measurement run under the default work root uses it.

Measured (installed bc-radiance 2070.6.0, qwen27b-tp3-long-q8, decode, 1 stream, gpu lease per arm, ABBA):

| Arm | tok/s |
|---|---|
| stock profile (scratch work root) | 199.8 / 199.4 (201.9 in an earlier pair) |
| efficient default (default work root) | 193.3 / 193.5 |

Cost of the efficient default on the 27B 1-stream decode: about 3-4 percent, with about 25 percent less board power
and prefill unchanged. Releases 2060.8.4 through 2070.6.0 are flat on stock (about 200.2 to 200.0), so the earlier
apparent drop between 2070.5.1 and 2070.6.0 was a profile mix in the bisect, not a code change.

Rule for A/Bs: run comparisons on a work root whose profile is stock, so an arm never differs by power setting.
