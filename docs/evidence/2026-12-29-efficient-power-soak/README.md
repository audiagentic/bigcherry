# Efficient power profile: 30-minute soaks of Glimmer and NemoChonk

29 December 2026 (AEDT), bc-radiance 2130.9.0, production layouts at `4f447750d`, one start each through the installed
launcher. The start logs show `default -> efficient (apply)`: RX 7900 XTX shader clock at most 2500 MHz with a -125 mV
offset, R9700 clock offset -300 MHz with a 210 W cap. Caps and offsets were back at stock after each stop.

A round is the Gate E load sample (eight clients, one long prompt beside replies) and then eight known-answer questions at
once. A soak stops at the first failed request, wrong answer, fault line in the engine log or stopped server. Board power
and shader clock were read every two seconds. Watts below are over the whole soak.

| Layout | Rounds in 30 min | Faults, wrong or failed | XTX A, B W, median (peak) | R9700 W, median (peak) | tok/s, 8 easy / 8 real / 1 real (median) | Repeat check |
| --- | --- | --- | --- | --- | --- | --- |
| `glimmer15-tp3-iq8r-bf16i8` | 43 | 0 | 188 (207), 181 (203) | 207 (235) | 710 / 376 / 132 | 4/4 in all rounds |
| `nemochonk-tp3-xtx` | 65 | 0 | 173 (199), 164 (193) | 155 (178) | 1055 / 567 / 170 | 3/4 in all rounds |

NemoChonk: one of four real prompts differs on a second run. Gate E 2130.9.0 also recorded 2/4 under adaptive drafting and
4/4 with a fixed window. Not examined further.

What this does not show: thirty minutes is not long-term stability. Glimmer on two cards faulted twice under the XTX
undervolt earlier (GLM12); that two-card layout was not soaked and keeps stock power.

Per-round lines: [glimmer-rounds.txt](glimmer-rounds.txt), [nemochonk-rounds.txt](nemochonk-rounds.txt). Power samples:
[glimmer-power.csv](glimmer-power.csv), [nemochonk-power.csv](nemochonk-power.csv).
