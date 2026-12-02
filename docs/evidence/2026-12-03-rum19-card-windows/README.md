# RUM19 / RUM22 card windows 2 to 4 and Gate E for 2041.9.1

Three windows in which the production 27B (2 x 450,560 tokens, `qwen27b-tp3-2x440k`) was stopped, work ran on the freed cards, and the 27B was restarted. Preserved from task scratch. Times below are UTC as logged; the owner's time (AEDT) is UTC + 11 h, so the three windows ran 2026-12-03 05:35 to 07:32 AEDT. GPU use was under `agent-lease`; the F2s and ggml runs each held one 7900 XTX.

| Window | UTC 2026-12-02 | Steps (exit code) | Result |
|---|---|---|---|
| 2 | 18:35:09 to 18:36:58 | stop 0; F2s tail run 1; ggml-row-check 0; restart 0 | F2s: FAIL (the spike's own verdict: 2,180 cells, 180 failures, all M = 129); ggml: PASS, 547 + 8,286 checks, 0 failed, hashes of a second process identical (93 + 22 cases) |
| 3 | 19:56:40 to 20:01:23 | stop 0; install 0; Gate E 0; restart 0 | install of bc-radiance-2041.9.0, Gate E PASS: `2041.9.0 \| b6e9aab2 \| 183 s \| 25 s` |
| 4 | 20:25:42 to 20:32:00 | stop 0; install 0; Gate E 0; restart 0 | install of bc-radiance-2041.9.1, Gate E PASS: `2041.9.1 \| c9dd7c11 \| 282 s \| 22 s` (flashnext-4gpu to running, qwen27b-tp3-q8 to running) |

Window 2 note: the F2s step exited 1 because the spike reported failures, and the script went on to the ggml step regardless. That is what the window script did, not what it should do: it logged exit codes without acting on them (the replacement `tools/lab/radiance/lab-window.sh` stops at the first failed transition and never deletes the previous run directory).

## What each result is and is not

- **F2s (window 2).** The test ran with `F2S_PROVIDER=libr3d`, upstream's separate RDNA3 library from a development build; it says nothing about the deployed `libr3`. Counts, diagnosis (source analysis only) and limits: `../2026-12-03-rum19-f2s-device-spike/README.md`. `done_sequence` was not tested.
- **ggml-row-check (window 2).** The run was made from checkout `7becd18da`; its runner then used literal DeepSeek geometry (reading it with `rad-info` came later, same checker C++). Page: `../2026-12-03-rum22-s1-gfx11-ggml-rows/README.md`. It is a sampled correctness gate on one card, at the power setting the XTX pair ran with; plane relayout, pointer-table inputs, performance and the other ggml rows are not covered.
- **Gate E 2041.9.1.** Installed natively into a fresh root, verified, then flashnext-4gpu and qwen27b-tp3-q8 started, canaried (`Paris`) and stopped, at stock power. Release archive id `c9dd7c11`; pinned upstream `fe12b49a610b6b7f57f747a84369441a258fabe3` (version 2.4.1), engine tree `c94a3d30b85f662712e2e04b327902bcdeb46bb6`, config tree `1639665d73b24f1532073e29b0263396a6fb3fa6`, binary sha256 `7b71256c2b78c0194a08daac053fde312f3e67c6666db5886701bb53f16afb62`. The 2041.9.0 row's archive description mentions experimental patches: they are available source packages, not enabled stock behaviour.
- The 27B was restarted from 2041.9.1 after window 4 (the restart steps returned 0 immediately; the old start script did not wait for `/health`, so "restart rc=0" shows only that the launch command ran).

## Raw receipts (stored here, under 1 MB)

| File | sha256 |
|---|---|
| `receipts/gate-e-2041.9.0.txt` | `96e44f512f2648b4e18f449735fa3edf1e6805e2700b12e675c759b1656e48ef` |
| `receipts/gate-e-2041.9.1.txt` | `6fe5bbd6e22b951582c2d7f9c6eb12efe6e4c7eba2baf6cadfea7f6eb08c51fd` |
| `receipts/release-2041.9.1.receipt.json` | `aeb8c9526c0b1a6b1bb9f94858c1062ecae2daab2f9507075da4a9b73cfb7521` |
| `receipts/window2-ggml-summary.txt` | `3f8b04197541b14f8c879223e9d36d4e837305d9b64f7c4d2ab2386e98f07084` |
| `receipts/window2-steps.txt` | `ec252418e0024ea96791adcc4a19006ea10e1654515533c3423e1dac8895c594` |
| `receipts/window3-steps.txt` | `1cfec01bd599968218586e76287a2880ec6fed0b8904458d823bcfc82e27ed7f` |
| `receipts/window4-steps.txt` | `611a803f2b8208516e560f58857c2a2cb434f05215d593c12602ed2e99c93aaf` |
| `receipts/window2-f2s-verdict.txt` | `032216c7dfc3d1975e9a8978e5dac17a36c767bbdd90ea6cbd94813ad4a9b62b` |

## Raw receipts not stored (sha256)

| Item | sha256 |
|---|---|
| release-2041.9.1 archive (192,073,033 bytes) | `ef7f3cadab5cda6f036515668bc0bb4a32e1cc644d4272786500597968f08849` |
| window2 f2s.log (full, 474,998 bytes) | `8bd5e73bd8c581e7b880e180eb14bc222201cdce108b1c5261e498f0ca631ab0` |
| `bigcherryrad-c9dd7c11....tar.gz.sha256` (the release's checksum file) | `48926dc41202c4900ac569399a94a833c00e331fd8f3899c182395749f80391b` |
