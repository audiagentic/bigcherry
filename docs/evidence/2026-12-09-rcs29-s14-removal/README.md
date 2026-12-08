# RCS29 S14: libr3 removed

Restore tag: `rcs29-libr3-restore` (`14567a471`), the last commit that builds libr3.
Rehearsal before the removal: `../2026-12-09-rcs29-s13-rehearsal/`.

## What changed
- `components/libr3` is gone. Shipped kernel lists and the gfx1100 helper entry of `archs.yaml` name `libr3d-bc`.
- `libgeneric-gfx11` now ships `libgeneric_gfx11.so` (was `libr3_generic.so`), with no alias. The MoE helper looks for it beside
  `libr3d-bc.so`; the engine finds it by its exported marker.
- 591 libr3 rows: 129 moved to libr3d-bc, 462 dropped. The list, one entry per row with its group and reason, is
  `../../design/radiance-libr3-row-disposition.md`.

## This build (radiance lane of the removal branch)
- Component tests: PASS, including the 219 libr3d-bc built-plugin tests with no skip.
- Engine declare of all 25 shipped configurations: exit 0, no error line, same band set and same selected rows as the S13
  candidate. In the first pass two tp3 configurations printed the gfx1201 rank's library for some bands where S13 printed the
  gfx1100 rank's; three repeats of `qwen27b-tp3-long-q6bc` matched S13 exactly.
- Own-rows hardware check, `--reference-free`, one 7900 XTX: every own row met its expectation. Its list no longer needs libr4d.
- Served: `qwen27b-tp3-q8` and `flashnext-2xtx`, one run each. All 11 greedy texts equal the S13 control's and candidate's.
  Long TTFT and decode are level. tp3 8 streams read 693.5 tok/s against 703-708 in S13's arms.

## Not covered (accepted for S13/S14)
- No KL measurement: output equality is shown by identical greedy text.
- The control was a same-`main` build with libr3, not the released bundle.
- `attn_native` was run only at its default.

## Checks that changed with libr3 gone
- Row descriptors, MXFP4 launch dispatches, helper forms and pins, and the GEMM tuning-check answers were compared with a built
  libr3; they are now held to fixtures recorded from a build that had just passed those comparisons.
- The launch-config readers and the helper exports are compared with the engine's own `libr4d.so` (they passed against it
  unchanged).
- Deleted: checks that a libr3d-bc file equals libr3's copy.
- `patch-compose-check` and the pin-bump composition gate keep a gfx1100 pass, now over the gfx11 plugins' own compositions
  (`libr3d-bc`, `bc-iqr`, `libgeneric-gfx11`, `libr3d`): each is configured against the patched tree and every unit that reads a
  patch-touched file is compiled (host and device). On the production composition: 299 passes clean with gfx1201. The gate fails
  when a patch affects a libr4d unit that no gfx11 plugin compiles and `engines/radiance/gfx11-not-built.toml` does not list with a
  reason (48 units listed today), when a listed unit is compiled, and when the pin bump compiles nothing for an architecture.
- Lab tools that take a libr3 build (`unit_harness.py` gfx1100 builds, `rad32-r3-selftest.sh`, `ggml-row-check.sh`,
  `rad49-arbench.sh`, the LTX `native-c01-gate`) need one built from the tag.

## Byte compare of the own rows with libr3
The restore tag was built (radiance lane, exit 0, `libr3.so` present) and its `libr3.so` compared with this build's own rows on one
7900 XTX: 546 paired cases bit-equal; `logits_gemm_i8_bc`'s 8 cases differ from libr3's within their recorded tolerance
(rel. L2 9.8e-8), as before the removal.

The outputs of this `libr3d-bc` were then recorded (`tools/tests/release/fixtures/libr3d_bc_own_rows_outputs.json`: 570 case
outputs with their input hashes) and checked again on the second 7900 XTX: identical. The hardware check
(`--reference-free`) now fails on any change in those bytes, inputs or case list; `--record` writes a new record once a change is
understood.

To repeat the live compare:

```
git worktree add --detach <dir> rcs29-libr3-restore
# in <dir>: build the radiance lane, then
cp -a <this build>/radiance_home <scratch home>
cp <tag build>/radiance_home/kernels/libr3.so <scratch home>/kernels/
python tools/tests/release/own_rows_output_compare.py --build <this build> --home <scratch home> --models <models-root> --out <scratch>
```
Without `--reference-free`, under a one-card gpu lease. It holds while the tag's libr3 has the same ABI as the pin.
