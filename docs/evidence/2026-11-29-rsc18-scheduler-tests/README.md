# RSC18 steps 1-3: scheduler and KV tests on the patched source

Card-free. The pinned source with the `radiance` source's 34 patches (written by the compose checker's
`materialize_tree`; `kv.cpp`, `scheduler.cpp` and `sched_test.cpp` match a managed 2.3.0 build's source) built host-only
(`RAD_WITH_HIP=OFF`, `RAD_BUILD_TESTS=ON`, FFmpeg off), the four test programs and the `radtest_*` plugins, run by
ctest with the cards hidden. `ctest-summary.txt` is the run **with** the new cases in `rsc18-tests.diff`; the unchanged
tests also passed.

| Program | Cases | Checks |
|---|---:|---:|
| `sched_test` | 289 (288 upstream and patch + 1 probe) | 621098 |
| `mem_test` | 205 (204 + 1; ctest leaves out the performance cases) | 87712 |
| `kv_window_test` | 8 | 52549 |
| `paging_fence_test` | 3 | 14 |

## Step 1: what already exists, and the one gap

| Case | Existing test (one of several) |
|---|---|
| Mixed lengths | `kv_invariants_hold_over_random_interleavings_of_every_mutation` |
| Prefix copy-on-write | `kv_copy_on_write_on_fork` |
| Window wrap | `kv_window_group_recycles_below_the_window`, `rswa_ring_always_covers_the_last_w_tokens`, `kv_conv_slot_is_a_rolling_window` |
| Cancellation | `cancellation_frees_blocks_immediately`, `a_cancel_while_a_step_runs_ahead_keeps_the_request_until_that_step_commits` |
| Several page groups | `a_cache_over_mixed_block_sizes_indexes_every_group_at_their_lcm`, `a_hit_over_mixed_block_sizes_adopts_each_groups_own_blocks` |
| Sessions of 5 and 1 pages at block 16 | **missing**; added as `rsc18_sessions_of_65_and_1_tokens_need_six_blocks`: passes (six blocks admit both; with five the second is refused and takes nothing) |

## Step 2: errors in the running loop

- **NOTFOUND cannot be reached** (read, not tested as a property): a sequence is freed only when its request is closed or
  released, or at shutdown, each of which takes it off the running list; preemption keeps the sequence at zero tokens.
  The probe also asserts that both running requests have their sequences.
- **The plan's premise is wrong.** `KVManager::ensure` does not return only OK, FULL or NOTFOUND: through `grow_for` it
  returns the loan reclaim's error. Where the cache lends to the expert slab, that callback returns `RAD_E_DEVICE` or the
  slab's own error.
- **Demonstrated on the scheduler's fakes** (probe in the diff; two running requests, the older one's growth fails):

| `ensure` returns | Cached prefixes evicted | Newer, healthy request | Failing request |
|---|---:|---|---|
| device error | 3 rounds | preempted | failed as KV exhausted, `RAD_E_FULL` |
| pool full | 3 rounds | preempted | failed as KV exhausted, `RAD_E_FULL` |

  The two are indistinguishable: the real error is lost. Admission already does this correctly
  (`an_admission_allocator_error_keeps_its_status_without_cache_eviction`,
  `a_backing_allocation_failure_does_not_evict_prefix_cache`). How often a reclaim fails on real hardware is unknown; no
  occurrence was looked for here, and the probe does not show what the engine does afterwards. No code is changed.

## Step 3: page conservation

Covered for held, free, lent (the live mark), cache-only and referenced blocks by recounts after every operation in two
randomized tests: `kv_invariants_hold_over_random_interleavings_of_every_mutation` (5000 operations) and
`the_cache_tiers_and_pool_agree_over_random_interleavings`. **Not covered card-free:** the physical backing of an
elastic pool (committed against reserved memory). Nothing was added.

## Not wired into CI

Managed builds set `RAD_BUILD_TESTS=OFF` and CI runs only BigCherry's component tests, so neither these upstream
programs nor the two new cases run in CI. Wiring them in needs a managed patch for the cases and a host-only test job.
