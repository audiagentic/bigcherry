# Flash-Next stated-cache layout comparison — 30 December 2026

Historical comparison retained from the [previous layout page](https://github.com/audiagentic/bigcherry/blob/9a080438ee80a0f18a4c21791dfc78493ad5b711/docs/reference/engines/radiance/models/configs/flashnext-4gpu-1m-cache.md#performance). The original record does not establish an exact released bundle or raw workload identity for these rates. Do not use them as current-release qualification or a stock-engine comparison.

## Performance

Against flashnext-4gpu, 30 December 2026, means of two starts each. 77 MiB of experts were still in host memory in this run.

| | flashnext-4gpu | This layout |
| --- | ---: | ---: |
| Cache, tokens | 941,800 | 1,048,588 |
| Prompt of 24,338 tokens | 6.41 s | 6.51 s |
| 1 client, easy / real text, ms a step | 18.66 / 18.04 | 19.04 / 18.19 |
| 8 clients, easy / real text, tokens/s | 435 / 439 | 429 / 421 |
| First token with an image | 0.526 s | 0.549 s |

The runs stated 8,340 MiB for the RX 6900 XT, more than the 600 experts need; this layout states nothing. Since release 2140.2.0 every expert is on a card ([start record](../2026-12-30-rsc72-expert-placement/README.md)). The speed has not been measured again since.
