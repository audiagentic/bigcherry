# rad0096_h13_fixture_bridge

**Status:** untested
**Plan item:** KAB06

## Summary

Managed opt-in native fixture bridge for the H13 W4 gate/up cell: moe_gemm_q at
M1/E512/TK10/N1280/K2560, parts2, a_order=token, group128/a_group128,
dtype w4nl64a8i8h, ten complete sorted BF16 rows. Selected only by
experiment.h13-fixture-bridge on Radiance fe12b49a610b6b7f57f747a84369441a258fabe3,
ABI46. E512 describes an isolated synthetic op, not production rank ownership.

## Outcome

KFB1 binds the original H04 v3 capture, canonical BF16, native converted activation,
route identities, sorted tokens, expert offsets and all ten routed W4 code/table/scale
plane sets by SHA256. The bounded mirrored writer/reader rejects unsupported shapes,
encodings, length/trailing data, wrong digests, nonfinite inputs, incorrect fixed tables
and scales, absent/duplicate routed experts and wrong permutations. The original top-k
Route.slot is distinct from slots[model_expert], which selects the runtime table entry.

Replay --kfb FILE requires exactly one matching RKB descriptor and exactly one checked
row. --kfb-out FILE requests full checked output and its receipt. No --kfb preserves the
ordinary replay. Reference caches cannot supply bridge results. Imported selected planes
flow through kf_lay_table/kf_lay_weight and the provider layout/relayout once per entry;
no bridge-specific physical shuffle is performed. Policy 1 explicitly materializes the
502 unread entries with zero codes/scales plus the admitted fixed table/2^-13. Draft
policy 0's seeded fixed planes were incompatible with the provider and are refused.

Before checking, BF16 output is NaN-poisoned. Export requires every output finite and
complete, successful launch/readback, clean margins and exact immutable data bytes.
Device validation reads every admitted IN/WTAB byte, including physical table bytes;
margin-copy or synchronization failure refuses. Host operands and scratch are guarded.
Output stays private until finish confirms one successful checked row and all requested
timing checks. Completed temporary files are published without overwrite; a receipt is
required for admission. Failed, partial, unchecked, duplicate, skipped and timing-only
runs publish nothing.

The bridge row reports transport success. The independent matching-dtype all-element
numerical oracle must still admit the exported BF16 bytes; replay success is not a
numerical result. The receipt says numerical_oracle=pending and names the pinned source.

## Detail

With --bench, the existing native timer receives the checked physical buffers, with
input redraw and table rotation disabled. Exact immutable-byte and margin checks run
after timing batches. Host private timing outputs also have margins. A failed batch
withholds timing and prevents publication. These are warm frozen-content timings;
they are not ordinary rotated/cold timings or complete conversion-chain measurements.
The receipt's frozen field binds checked input identity; timing results live separately
in the replay report and are required to succeed before a requested export is published.

The standalone host target tests roundtrip, every refusal class, nonidentity mappings,
selected planes for all four operands and explicit unrouted materialization. Compile:

```sh
c++ -std=c++23 -I tools -I core -I abi -I tests tools/kfbridge.cpp tests/kfbridge_host_test.cpp -o <scratch>/kfbridge_host_test
HIP_VISIBLE_DEVICES=99 ROCR_VISIBLE_DEVICES=99 RAD_TEST_TMPDIR=<scratch>/tmp <scratch>/kfbridge_host_test
```

Actual RKB serialization, timer behavior, source mutations, composition and syntax were
also checked with narrow host-only probes during independent finish. Full native build,
provider/ABI-matched staged launch, device guard checks, all-element numerical output,
conversion correctness, A/A calibration and performance qualification remain H13 pilot
gates. No device or hardware performance claim follows from host tests. No production
recipe, pin, archive, installation or serving behavior is changed.

## Upstream

Local diagnostic ownership on the existing pin. No upstream commit.

## Host evidence

The independent masked run passed 226 assertions in six cases, an actual pinned RKB
save/load round trip, and the existing layout entry points with counting host hooks.
The frozen host timer accepted unchanged inputs and refused input writes, output
margin corruption and launch failure. Six compiled source mutations were caught,
covering the fixed table, second-level scale, nonfinite weight scales, unchecked
guards, unlaunched output and incomplete BF16 output. The opt-in seam ships with
native device qualification pending. The matched gfx1100 build and H13 pilot will
collect actual provider layout, launch, readback and oracle evidence.
