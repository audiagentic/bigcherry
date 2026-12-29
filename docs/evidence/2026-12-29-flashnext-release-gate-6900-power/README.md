# Flash-Next fresh start with two lanes, and a clock and cap rule on the RX 6900 XT

29 December 2026 (AEDT). Lane build of `main` at `de5ea0f40` (after bundle 2130.9.0), production `flashnext-4gpu` file of
that commit with a private port, fresh work root, one start per check. These check that a change starts and restores the
cards. They are not speed comparisons.

## Fresh plan, stock power

The second lane at first made a fresh plan miss by 1 MiB (#4023, #4030). With the fix:

- the start measured and served; all three helpers reported `prequeue=on lanes=2 wanted=2 reason=ready` (rows 4 and 32);
- pre-queue tables took 1,688,584 device bytes on each helper;
- decode steps under a fixed load ([load.py](load.py)): 19.65 ms at one client (277 steps), 43.97 ms at eight (180 steps);
- clean stop; clocks, caps and offsets of all four cards equal before, during and after.

## RX 6900 XT rule (#4031)

The same start with a profile holding one rule, helper on gfx1030: `sclk_max_mhz: 2000`, `power_cap_w: 272`. Before the
fix the start was refused, because this card lists no voltage offset range.

| RX 6900 XT | Shader clock maximum | Power cap | Voltage offset |
| --- | ---: | ---: | ---: |
| Before | 2569 MHz | 303 W | 0 mV |
| Serving | 2000 MHz | 272 W | 0 mV |
| After stop | 2569 MHz | 303 W | 0 mV |

The other three cards did not change. Same load: 19.77 ms a step at one client, 45.65 ms at eight. One start each, so the
difference from the stock start is not a measured effect of the rule.
