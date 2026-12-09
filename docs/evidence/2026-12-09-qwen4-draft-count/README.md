# Qwen4 draft count on the shipped config (ENG19, ENG20)

Installed bc-radiance 2060.8.3, shipped config `qwen4-tp2-xtx-iq4r` (two 7900 XTX, KV i8, no helper), settings changed with
`arm_yaml.py` only. One fresh start per arm, one request at a time on four prompts (128 tokens, greedy), then two long
prompts and four requests together. Decode tok/s is the engine's decode token count over its decode step time; prefill is
not included. One launch per arm: screening, not ABBA.

| Drafts | code | explain | reason | story | long | long2 | 4 together | ms/step, one request | ms/step, 4 together |
|---|---|---|---|---|---|---|---|---|---|
| 3 (shipped) | 253 | 308 | 234 | 199 | 165 | 252 | 628 | 10.6 | 13.7 |
| 7 | 330 | 205 | 211 | 166 | 151 | 263 | 714 | 12.1 | 16.2 |
| 7, `draft-short-from` 2 | 330 | 239 | 212 | 165 | 150 | 264 | 656 | 12.1 | 17.2 |

5 drafts did not start (the engine reported an incomplete plan; not investigated).

Reading: 7 drafts help code (+30 %) and four requests together (+5 to +14 %) and hurt three of four single prompts
(explain -22 to -33 %, reason -10 %, story -17 %) and the long prompt (-9 %): a step costs 1.5 ms more and most text
does not accept more tokens. Chosen token hashes differ between 3 and 7 drafts on all six requests, so the verification
shape changes the greedy text on this model more than on the 27B (3 of 12); not yet explained. Result: keep 3 drafts.
The shipped Qwen4 baseline at 3 drafts is the first row.
