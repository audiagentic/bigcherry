# GLM10: two-piece pipelined prefill for Muse Glimmer (experiment glm10-pipelined-prefill)

Date: 2026-12-22 (AEDT). Patch: `rad0128_glm10_pipelined_prefill`, state untested, experiment only.
Build: one experiment lane build under `<work-root>/builds`; every pair runs pipelining off then on in the same
build, same model (`<models-root>` Muse Glimmer 1.5 30B IQ8R), stock power, fresh work root, `tp-wire: exact`,
temperature 0, 5 logprobs, each prompt starting with its own tag (no prefix reuse). Scripts and raw results:
`<dev-root>/tmp/bigcherry/glm10-pipe/card/` (`run.sh`, `driver.py`, `compare.py`, `out/`).

## What identical means

`compare.py` requires equal text, tokens, token logprobs and top logprobs. Concurrent requests change the batch
position, which changes the reduction order in the last bits (engine spec section 17), in the off arm as much as the
on arm. They are therefore not an exactness test. The control (`ctl2`) runs with `deterministic: true`, one request at
a time, two-prompt requests sent as one request, arms off, on, off2.

## Results

TP2 control (`ctl2`, no drafter, two 7900 XTX, int8 KV): off vs off2 identical on all 8 rows; off vs on identical on
all 8 rows. 32K cold prefill 21.8 s to 15.6 s; 4K 4.0 to 3.3 s; a decode beside a 32K prefill (one request, two prompts)
27.4 s to 21.8 s. 0 GPU faults.

TP3 (`tp3`, drafted, XTX+XTX+R9700 owned split, int8 KV): every solo row identical (4K, 32K twice, 128K, four rate rows).
Prefill tok/s off to on: 32K 1761 to 2198 and 1760 to 2182; 128K 1434 to 1493 and 1387 to 1487. Only the four rows
that run concurrently differ (see above). One concurrent row, a 768-token drafted decode that a 32K prefill joins
after 2 s, took 4.6 s off and 5.8 s on; the control for TP3 is not read yet and the drafted decode beside prefill
stays serial (drafter rows), so this is treated as timing of the join until the control says otherwise.

TP2 no-drafter pair (`tp2nd`): solo warm row identical; the four concurrent rows differ in the same way as above and
were settled by `ctl2`.

## Open before any promotion

- Read since: `ctl3` passes (off=off repeat and off=on identical, solo 32K 22.6 to 17.6 s); drafted TP2 int8 solo and pair rows identical, 32K 1748 to 2494 tok/s, 128K 1482 to 2014; bf16_i8 TP2 solo rows identical, 32K 1746 to 2490, 128K 1479 to 2008. Only concurrent rows differ, as in the controls.
- Steps with drafter rows or a checkpoint cut stay serial by design; the gain is for prompts of at least 1024 rows
  per step.
- Packed bf16_i8 at TP3 is refused at declaration (GQA8 ranks); not a GLM10 claim.
- No claim of a lossless result beyond the rows above; drafter quality after a pipelined prefill is not measured
  (output identity does not show it).
