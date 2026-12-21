# NCK07 first TP3 activation

This is diagnostic evidence only. The scratch runtime used the 2.11.0 engine from
`nck07-profile-02` with separately linked gfx1100 libraries and a host plugin with
explicit embedding and output spans. See [binary fingerprints](pair.sha256).
The trial predates the draft span change. No deployment marker was written.
A limited CPU build was in progress. Repeat on a single matched build before selecting a layout.

## A with BF16 and drafting off

The [pair config](../../../engines/radiance/configs/candidates/nemochonk-tp3-pair.yaml)
ran under the GPU lease with explicit rank devices in XTX/XTX/R9700 order and an
8192 MiB host pool. The first chat request answered 2 + 2 with 4. See the
[raw control output](pair.jsonl). Cold rates include time to first output and request overhead.

| Clients | Output tokens | Wall tokens/s | Decode ms/step |
|---|---|---|---|
| 1 | 256 | 20.45 | 48.552 |
| 4 | 1024 | 33.27 | 119.210 |

| Cold prompt tokens | Cached tokens | First output, s | Prompt tokens/s |
|---|---|---|---|
| 8190 | 0 | 3.629 | 2257 |
| 32766 | 0 | 14.710 | 2227 |

| Rank | Q heads | GDP | Dense | Shared | Experts | KV allocation | Free at settle |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 10 | 6144 | 1536 | 204 | 45.16 MiB | 3.13 GiB |
| 1 | 0 | 10 | 6144 | 1536 | 204 | 45.16 MiB | 3.13 GiB |
| 2 | 16 | 4 | 0 | 1024 | 104 | 5.45 GiB | 8.26 GiB |

The pool reported 631072 tokens across four slots capped at 262144 each. These are
startup figures. No 1M fill, peak allocation, quality or stability claim follows.
The mover reported zero staged traffic on all ranks. The first B attempt encountered
a busy port before launch. The driver now waits up to 60 s for release.

## Loader findings

The real checkpoint needs four additional gfx1100 registrations for vision attention,
sigmoid routing and inverse scatter/gather. An equal three-way vocabulary split fails
on 262144 rows. Use the existing padded partition boundaries 0, 87424, 174848,
262144 for tokens and output and apply the same ranges to a sharded draft head.
Keep host and HIP plugins together. Validate actual rank spans and compare to a
same-build TP1 capture before evaluating MTP, mixed cache or helper performance.
