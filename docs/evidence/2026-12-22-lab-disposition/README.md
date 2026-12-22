# Lab, design and experiment paths: what each is still for (BRC05)

22 December 2026 (AEDT). An audit only: nothing is moved or removed, and any move or removal needs the owner's approval.
The verdict of each of the 323 paths (1,046 tracked files) is in [paths.tsv](paths.tsv), with how many files of each
kind refer to it and one example.

## How a verdict was reached

A reference is the path, or the bare file name, appearing in another tracked file, or a Python import of a module in the
path ([classify.py.txt](classify.py.txt)). The first kind that applies decides.

| Verdict | Meaning | Paths | Files |
| --- | --- | ---: | ---: |
| active | a test, workflow, tool, engine or config file refers to it | 165 | 639 |
| HOLD (open plan) | an open plan item refers to it | 19 | 49 |
| HOLD (reference docs) | a reference document refers to it | 12 | 83 |
| concluded | only completed plans, evidence, design or history refer to it | 94 | 234 |
| retire candidate | nothing else in the repository refers to it | 33 | 41 |

Nothing is marked archive or graduate: both are decisions about a particular tool that a reference count cannot make.

## Limits

- "active" leans high: a comment that names a file counts.
- Uses from outside the repository (host launches, another project, habit) were not checked, so a retire candidate is a
  candidate, not a proof.
- Offline link checks and archive restores were not run; nothing was moved.

## Retire candidates, by group

- `docs/archive/`: the overview and README files, the benchmarks, experiments, guides and releases folders and one
  findings note. Already archived; removing them gains little.
- `tools/lab/radiance/`: the `rad20-*`, `rad25-*`, `rad29-*` and `rad32-*` shell and Python probes, two mailbox
  benches, `dispatch-gap-bench.hip`, `aql_engine_wait.py`, `kernel_trace_summary.py`, `hc-wdump-libr4d-patch.py`,
  `decode-logprobs-run.sh`, `n4-kld.sh`, `prequeue_token_check.py`, `unit_burst.py`, `xtx27-PROGRESS.md`.
- `experiments/radiance/`: three `RAD46` folders (pair decode, pair DPP, quad add).
- `tools/lab/smoke-models/`, `docs/design/ltx25-iq8r-tp3-handoff.md`.

## Review documents

`docs/design/radiance-integration-review-20261125.md` belongs to the completed RCS15, so it is concluded.
`docs/design/radiance-serve-config-review-20261125.md` is referred to by the open WSL01, so it is held there.
