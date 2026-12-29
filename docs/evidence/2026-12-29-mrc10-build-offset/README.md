# Cold first token on the same Flash-Next source

The local build took **4.06 ms less** on average (−0.053%). The two release launches differed by 8.01 ms. This session does not reproduce the 0.53% slowdown of 5 December. It cannot separate host build effects from session drift.

| Order | Build | Mean seconds | Second minus first for this build |
|---|---|---:|---:|
| A1 | 2130.9.0 bundle | 7.651884 | |
| B1 | Local stock | 7.645821 | |
| B2 | Local stock | 7.641825 | −0.052% |
| A2 | 2130.9.0 bundle | 7.643876 | −0.105% |

Each launch used its own fresh plan on the tag's four-card layout, stock power, mixed heat, one-second histogram and an exclusive build lease. After a short canary and one uncounted fill, the parity driver’s cold workload ran seeds 501–508, one stream, temperature zero, 27,000 target tokens and eight output tokens. The [32 client times](fills.csv) include prompt hashes and actual lengths. Every measured request had zero cached tokens and 16 prompt steps. The shared capacity was 524,288 tokens and the owner map SHA-256 was `4e353e1a81bf6b4860e92cf2f652b2a427097446c1d2aab81c2cc2149dc271d3` throughout. The offset compares the average of B1 and B2 to the average of A1 and A2. Each drift uses its first launch as denominator.

## Build checks before launch

Both builds used clean commit `5fc0f0e08358c3d3755aab75f8555e5ac711eb50` with identical source slice and generated compile input hashes. Recorded configure options differed only in compiler, archive tool and launcher paths. Both used ROCm 7.2.4 and AMD clang and LLD 22. GCC 14.2.0 came from Ubuntu package revisions 4ubuntu2~24.04.2 and .1 respectively. CMake was 3.28.3 and 4.5.2.

- [Runtime inventory](runtime.tsv) lists path, release presence and local presence under bin, data and radiance_home. Three byte-identical YAML files moved under radiance_home locally. The local tree also held nine utilities and 29 kernel bank files.
- [SHA-256 and dynamic link order](hashes.csv) cover the common ELF members, host text and HIP fat binaries. The local engine adds libcrypto.so.3 first. The remaining engine dependencies agree in order. Host text differs. Dynamic dependencies do not reconstruct object link order.
- Five fat binaries differ. [Device comparison](device.txt) with tools/lab/radiance/kernel_code_compare.py found 15,445 matching device symbols counted per target and library across those five, with none changed, added or missing.

## Gate

The largest recorded drift of one build across sessions remains 0.9% (MRC10). Round that maximum up to a tenth of a percentage point. Apply 0.9% as a floor to the Flash-Next parity cold first-token gate at comparison and history time. Keep wider measured spreads and leave the stored record intact. Two adjacent launches alone cannot estimate between-session variation. A suspected 1% regression needs repeated matched pairs from the same build origin. Mixed or unknown origins still warn and prevent attribution to code whatever the metric verdict.

A real loss below 0.9% can pass each release and accumulate unseen, so check history against the oldest comparable baseline.
