"""RSC17 step 3: reconstruct rank 2's KV cost from a served start's log, then apply it to the refused start.

Card-free arithmetic, standard library only. All inputs are figures the two engine logs print (see README.md).
"""
import math

KIB_PER_MIB = 1024
COMMON_MIB, RANK2_OWN_MIB, RANK01_OWN_MIB = 12431, 23217, 12196
T_COMMON, T_OWN, KV_ONE_262144_BYTES = 491206, 942016, 7_288_651_776
RANK2_CEILING_GIB = 49.66                       # printed to two places: 8 sequences at 262144 tokens
RANK2_PAGE_KIB = 392                            # one kv_attn page of 16 tokens
RANK01_PAGE_KIB, RANK01_FIXED_MIB = 196, 880.88 + 45.62     # printed: page, state, capped draft window


def fixed_range(pool_mib, tokens):
    """Fixed KiB (low exclusive, high inclusive) for which floor((pool - fixed) * 16 / page) == tokens."""
    budget = pool_mib * KIB_PER_MIB
    return budget - (tokens + 1) * RANK2_PAGE_KIB / 16, budget - tokens * RANK2_PAGE_KIB / 16


common, own = fixed_range(COMMON_MIB, T_COMMON), fixed_range(RANK2_OWN_MIB, T_OWN)
low, high = max(common[0], own[0]), min(common[1], own[1])
assert low < high, "the common and own token counts do not admit one fixed cost"
fixed = math.floor(high / 4) * 4                # a whole number of 4 KiB
assert low < fixed
print(f"rank 2 fixed: {low:.1f} < KiB <= {high:.1f}; using {fixed}")

one = math.ceil((262144 * RANK2_PAGE_KIB / 16 + fixed) / KIB_PER_MIB)
assert one == KV_ONE_262144_BYTES >> 20, one
ceiling = (8 * 262144 / 16 * RANK2_PAGE_KIB + fixed) / KIB_PER_MIB ** 2
assert abs(ceiling - RANK2_CEILING_GIB) <= 0.005, ceiling
print(f"checks: one session at 262144 = {one} MiB (logged), worst case = {ceiling:.3f} GiB (logged {RANK2_CEILING_GIB})")

need2 = math.ceil((524288 * RANK2_PAGE_KIB / 16 + fixed) / KIB_PER_MIB)
need01 = math.ceil(524288 * RANK01_PAGE_KIB / 16 / KIB_PER_MIB + RANK01_FIXED_MIB)
share = COMMON_MIB / need2
assert f"{share:.1f}" == "0.9", share           # the refused start printed 0.9 full-length sessions
assert need2 > COMMON_MIB and need2 <= RANK2_OWN_MIB and need01 <= RANK01_OWN_MIB
print(f"524288 tokens: rank 2 needs {need2} MiB, ranks 0/1 need {need01} MiB")
print(f"common split {COMMON_MIB} MiB = {share:.3f} of a session: refused, short {need2 - COMMON_MIB} MiB")
print(f"own pools: rank 2 {RANK2_OWN_MIB} MiB (spare {RANK2_OWN_MIB - need2}), "
      f"ranks 0/1 {RANK01_OWN_MIB} MiB (spare {RANK01_OWN_MIB - need01}); every rank holds the session")
