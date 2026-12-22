"""The serving manifest v1 admission rule (spec §5.2, amendment 5) and a model of the engine's VRAM split, used to generate
the shared admission vectors (docs/design/serving-manifest-v2/admission-vectors.json).

Two consumers read the same vectors, so they cannot drift apart:
- the contract test (test_serving_manifest_v1_contract.py) regenerates them from this module and checks every verdict;
- rad0011's check test (engines/radiance/tests/plan_memory/plan_check_test.cpp) runs bc_plan_memory_check on each pair
  and requires the same verdict and refusal text.

`resolve` follows Radiance's vram_budget_resolve (core/mem/vram_budget.cpp, from the claimable figure on: the cache and expert split, the prefill staging region and who pays for it, and the MiB rounding of the cache) closely enough that it
reproduces the production example's measured plan byte for byte; the contract test checks that.

Run as a script to rewrite the vectors file: python3 tools/tests/core/serving_admission_model.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

MIB = 1024 * 1024
ALIGN = 4096                        # RAD_ALIGN_UNIT (abi/rad_format.h)
MAX_BYTES = 2**53 - 1               # I-JSON: the v1 byte-count range
STEP = 8192                         # the claimable reading's step between starts (RSC03 A3)
VECTORS = Path(__file__).resolve().parents[3] / "docs/design/serving-manifest-v2/admission-vectors.json"


def to_mib(b: int) -> int:
    return b // MIB if b > 0 else 0


def to_mib_up(b: int) -> int:
    return (b + MIB - 1) // MIB if b > 0 else 0


def resolve(*, claimable: int, statics: int, kv_ceiling: int, kv_one: int, expert_ceiling: int, expert_floor: int,
            lends: bool, layer_max: int) -> dict:
    """The split vram_budget_resolve makes of `claimable` (placement neither all_vram nor layer_offload, no KV streams)."""
    statics = min(statics, claimable)
    elastic = max(claimable - statics, 0)
    kv_cap = kv_ceiling if kv_ceiling > 0 else elastic
    if kv_cap + expert_ceiling <= elastic:
        kv, exp = kv_cap, expert_ceiling
    elif lends:
        exp = min(expert_floor, elastic)
        kv = min(kv_cap, max(elastic - exp, kv_one))
        exp = min(max(expert_ceiling, expert_floor), elastic - kv)
    else:
        kv = min(kv_cap, max(elastic - expert_ceiling, kv_one))
        exp = min(expert_ceiling, elastic - kv)
    kv = min(kv, elastic)
    exp = max(exp, 0)
    weights = max(statics + exp, MIB)
    stage = 0
    if layer_max > 0 and expert_ceiling > exp:
        f = (expert_ceiling - exp) / expert_ceiling          # a C++ double, as upstream
        one = (math.ceil(f * layer_max) + ALIGN - 1) // ALIGN * ALIGN
        if lends:
            if exp - 2 * one >= expert_floor:
                stage, exp = 2 * one, exp - 2 * one
                weights = statics + exp
            elif kv - 2 * one >= kv_one:
                stage, kv = 2 * one, kv - 2 * one
        elif 2 * one < exp:
            stage, exp = 2 * one, exp - 2 * one
            weights = statics + exp
    weights_mib = to_mib_up(weights)
    kv_mib = to_mib(max(kv - (weights_mib * MIB - weights), 0))
    if kv_ceiling > 0 and kv >= kv_ceiling and kv_mib * MIB < kv_ceiling:
        kv_mib = to_mib_up(kv_ceiling)
    return {"claimable": claimable, "statics": statics, "elastic": elastic, "experts": exp, "kv": kv, "stage": stage,
            "kv_resolved": kv_mib * MIB, "expert_floor": expert_floor, "kv_ceiling": kv_ceiling,
            "expert_ceiling": expert_ceiling}


def plan(vram: dict, *, kv_one: int, capacity: int, unit_max: int) -> dict:
    """A complete rad0011 plan document around a VRAM split (host and checkpoints fixed: not what these vectors test)."""
    return {
        "plan_version": 1, "producer": "radiance --plan-memory (rad0011)",
        "host": [{"name": "host_arenas", "bytes": 11665408, "residence": "pinned",
                  "from": "engine plan (rad0011: arena_host_bytes)", "remedy": ""}],
        "checkpoints": {"slot_bytes": 117938964, "floor_slots": 8, "want_slots": 72, "from": "engine plan (vectors)"},
        "kv_one_session": {"bytes": kv_one, "from": "engine plan (vectors)"},
        "host_kv_tier": {"slot_bytes": 64, "block_tokens": 16, "pool_tokens": 4096, "from": "engine plan (vectors)"},
        "vram": {**vram, "from": "engine plan (vectors)",
                 "cards": [{"capacity": capacity, "free": capacity - 64 * MIB,
                            "engine_expert_plane": vram["expert_ceiling"], "expert_unit_max": unit_max}]},
        "host_pool_mib": 9216,
    }


def _short(what: str, live: int, verb: str, bound: int) -> str:
    return f"{what}: live {live} bytes {verb} {bound} bytes"


# The expert floor, the expert ceiling and each card's expert plane are arithmetic from the helper owner map, which a
# changed expert ranking moves: they are not compared, and residency is held to the live floor.
_STABLE = ("statics", "kv_ceiling")
_EXPECTED_TERMS = ("statics", "experts", "stage", "kv_ceiling", "expert_floor", "expert_ceiling")
_LIVE_TERMS = ("claimable", "statics", "experts", "stage", "kv_resolved", "kv_ceiling", "expert_floor", "expert_ceiling")


def admit(expected: dict, live: dict) -> dict:
    """The VRAM part of bc_plan_memory_check, in its order. Returns {"admit": True} or a refusal:
    {"admit": False, "class": "input" | "plan" | "admission", "needle": text the C++ refusal contains}."""
    ev, lv = expected["vram"], live["vram"]
    terms = [ev.get(k, -1) for k in _EXPECTED_TERMS] + [expected["kv_one_session"]["bytes"]]
    terms += [lv.get(k, -1) for k in _LIVE_TERMS]
    if any(not isinstance(v, int) or not 0 <= v <= MAX_BYTES for v in terms):
        return {"admit": False, "class": "input",
                "needle": "plan check: the VRAM terms must be byte counts in [0, 2^53 - 1]"}
    for k in _STABLE:
        if lv[k] != ev[k]:
            return {"admit": False, "class": "plan", "needle": _short(f"VRAM {k}", lv[k], "differ from the planned", ev[k])}
    lc, ec = lv["cards"], ev["cards"]
    if len(lc) != len(ec):
        return {"admit": False, "class": "plan",
                "needle": f"plan check: the live plan has {len(lc)} card(s), the manifest's {len(ec)}"}
    for i, (l, e) in enumerate(zip(lc, ec)):
        if l["capacity"] < e["capacity"]:
            return {"admit": False, "class": "plan",
                    "needle": _short(f"card {i} capacity", l["capacity"], "fall short of the planned", e["capacity"])}
        for k in ("expert_unit_max",):
            if l[k] != e[k]:
                return {"admit": False, "class": "plan",
                        "needle": _short(f"card {i} {k}", l[k], "differ from the planned", e[k])}
    if lv["experts"] < lv["expert_floor"]:
        return {"admit": False, "class": "admission",
                "needle": _short("admission: expert residency", lv["experts"], "fall short of the required",
                                 lv["expert_floor"])}
    total = ev["statics"] + lv["experts"] + lv["stage"] + lv["kv_resolved"]
    if lv["claimable"] < total:
        return {"admit": False, "class": "admission",
                "needle": _short("admission: claimable VRAM", lv["claimable"], "fall short of the required", total)}
    return {"admit": True}


# ---- the vectors ---------------------------------------------------------------------------------------------------

# The production example's geometry (example.flashnext-4gpu.json): the cache lends, no expert floor, every expert on
# the host tier, so the staging region comes out of the KV.
PROD = dict(statics=5800083456, kv_ceiling=31511797760, kv_one=5557452800, expert_ceiling=6351237120, expert_floor=0,
            lends=True, layer_max=1293066240)
PROD_CARD = dict(capacity=34208743424, unit_max=2535424)
PROD_CLAIMABLE = 31198251000
A3_READINGS = (31198251000, 31198242808, 31198234616, 31198242808)

# A lab geometry with resident experts above a host-pool floor: the cache is capped at its ceiling, so expert
# residency takes what is left and moves with claimable, and the staging region is paid by the experts while they
# stay above their floor, by the KV once they would not.
LAB = dict(statics=2048 * MIB, kv_ceiling=8192 * MIB, kv_one=512 * MIB, expert_ceiling=4096 * MIB,
           expert_floor=1024 * MIB, lends=True, layer_max=512 * MIB)
LAB_CARD = dict(capacity=16384 * MIB, unit_max=4 * MIB)


def _pair(geo: dict, card: dict, expected_claimable: int, live_claimable: int) -> tuple[dict, dict]:
    kv_one = geo["kv_one"]
    return (plan(resolve(claimable=expected_claimable, **geo), kv_one=kv_one, **card),
            plan(resolve(claimable=live_claimable, **geo), kv_one=kv_one, **card))


def _experts_pay(geo: dict, claimable: int) -> bool:
    """In the LAB range the cache sits at its ceiling unless it paid for the staging region."""
    v = resolve(claimable=claimable, **geo)
    return v["stage"] > 0 and v["kv"] == geo["kv_ceiling"]


def _lowest(pred, lo: int, hi: int) -> int:
    """The lowest claimable in [lo, hi] where pred holds (pred monotone: false below, true from there on)."""
    assert not pred(lo) and pred(hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if pred(mid) else (mid, hi)
    return hi


def resolver_vectors() -> list[dict]:
    out = []

    def add(name, why, geo, card, exp_c, live_c):
        expected, live = _pair(geo, card, exp_c, live_c)
        out.append({"name": name, "kind": "resolver", "why": why, "expected": expected, "live": live,
                    "verdict": admit(expected, live)})

    for i, reading in enumerate(A3_READINGS):
        add(f"prod-a3-reading-{i + 1}", "an RSC03 A3 claimable reading against the measured plan: admitted",
            PROD, PROD_CARD, PROD_CLAIMABLE, reading)
    for k in range(1, 4):
        add(f"prod-minus-{8 * k}k", f"{8 * k} KiB less claimable than measured: the measured split no longer fits, "
            "the live one does", PROD, PROD_CARD, PROD_CLAIMABLE, PROD_CLAIMABLE - k * STEP)

    # The staging payer switch (review B1): at the measured claimable the experts pay; one step lower they would fall
    # below their floor, so the KV pays and loses the whole region at once.
    switch = _lowest(lambda c: _experts_pay(LAB, c), 10000 * MIB, 14000 * MIB)
    assert not _experts_pay(LAB, switch - STEP)
    add("lab-stage-payer-switch", "the staging region moves from the experts to the KV: admitted",
        LAB, LAB_CARD, switch, switch - STEP)

    # Expert residency moving with claimable in 8 KiB steps, above its floor, with a lender (review B3: the live stage
    # moves too, and must not be compared as a stable consumer).
    base = switch + 64 * MIB
    for k in range(1, 5):
        add(f"lab-experts-minus-{8 * k}k", f"{8 * k} KiB less claimable: expert residency and staging move, admitted",
            LAB, LAB_CARD, base, base - k * STEP)

    moved = [v for v in out if v["name"].startswith("lab-experts-minus-")]
    assert len({v["live"]["vram"]["experts"] for v in moved}) == len(moved), "residency must move at every step"
    assert any(v["live"]["vram"]["stage"] > v["expected"]["vram"]["stage"] for v in moved), "a step must grow the stage"

    # Expert residency below its host-pool floor: one session's KV wins the resolver's split and pushes residency under
    # the floor. The check refuses it; the refit (admission.cpp) gives the floor back before the engine gets here.
    low = LAB["statics"] + LAB["expert_floor"] + LAB["kv_one"] - 64 * MIB
    add("lab-experts-below-floor", "one session's KV pushes expert residency below the floor: refused",
        LAB, LAB_CARD, base, low)

    # No lender: experts first, the cache keeps the rest.
    nolend = {**LAB, "lends": False}
    add("lab-no-lender-minus-8k", "no lender, 8 KiB less claimable: admitted", nolend, LAB_CARD, base, base - STEP)

    # The ceiling round-up: a cache given its whole ceiling is rounded up to cover it.
    full = resolve(claimable=base, **LAB)
    assert full["kv"] == LAB["kv_ceiling"] and full["kv_resolved"] == LAB["kv_ceiling"]
    add("lab-kv-ceiling-roundup", "the cache at its full ceiling is rounded up to cover it: admitted",
        LAB, LAB_CARD, base, base - STEP)
    return out


def _small(**vram) -> dict:
    """The boundary fixture: statics 3000, kv_ceiling 7000, kv_one 500, no expert floor, resolved KV 5000 (required total
    3000 + 0 + 200 + 5000 = 8200). Live plans built by hand stand in for a resolver that over-allocates."""
    v = {"claimable": 9000, "statics": 3000, "elastic": 6000, "experts": 0, "kv": 5000, "stage": 200,
         "kv_resolved": 5000, "expert_floor": 0, "kv_ceiling": 7000, "expert_ceiling": 100}
    kv_one = vram.pop("kv_one", 500)
    cards = vram.pop("cards", None)   # [(capacity, engine_expert_plane, expert_unit_max)] for a world of several cards
    v.update(vram)
    p = plan(v, kv_one=kv_one, capacity=10000, unit_max=10)
    p["vram"]["cards"][0]["free"] = 9900
    if cards:
        p["vram"]["cards"] = [{"capacity": c, "free": c - 100, "engine_expert_plane": plane, "expert_unit_max": unit}
                              for c, plane, unit in cards]
    return p


def boundary_vectors() -> list[dict]:
    out = []
    base = _small()

    def add(name, why, live, expected=None):
        expected = expected or base
        out.append({"name": name, "kind": "boundary", "why": why, "expected": expected, "live": live,
                    "verdict": admit(expected, live)})

    add("capacity-equal", "claimable equals the required total: admitted", _small(claimable=8200))
    add("capacity-one-short", "one byte short of the required total: refused", _small(claimable=8199))
    add("kv-resolved-over-card", "a resolved KV one byte past what fits: refused", _small(kv_resolved=5801))
    add("measured-kv-not-an-input", "the live kv share is not an input", _small(kv=0))
    add("kv-below-one-session", "resolved KV 499, one session 500: admitted, no amount of KV is required",
        _small(kv_resolved=499))
    big = _small(kv_one=4500)
    add("session-above-pool", "one session (4500) above the resolved KV (100): admitted",
        _small(kv_one=4500, kv_resolved=100), expected=big)
    huge = _small(kv_ceiling=MAX_BYTES)
    add("ceiling-at-schema-max", "kv_ceiling 2^53 - 1: admitted", _small(kv_ceiling=MAX_BYTES), expected=huge)
    add("ceiling-past-schema-max", "kv_ceiling 2^53: refused as invalid input",
        _small(kv_ceiling=MAX_BYTES + 1), expected=_small(kv_ceiling=MAX_BYTES + 1))
    missing = _small()
    del missing["vram"]["kv_resolved"]
    add("kv-resolved-missing", "a live plan without kv_resolved: refused as invalid input", missing)
    add("live-stage-grew", "a live stage above the measured one is not plan drift (review B3): admitted",
        _small(stage=201))
    add("statics-differ", "statics are a stable fact: a different value is plan drift", _small(statics=3001))
    add("expert-ceiling-moved", "the expert ceiling moves with the expert ranking: not compared", _small(expert_ceiling=101))
    add("kv-ceiling-differs", "the KV ceiling is a stable fact", _small(kv_ceiling=7001))
    floor_plan = _small(expert_floor=100, experts=100)
    add("experts-at-floor", "expert residency equal to its floor: admitted", _small(expert_floor=100, experts=100),
        expected=floor_plan)
    add("experts-below-floor", "expert residency one byte below its floor: refused",
        _small(expert_floor=100, experts=99), expected=floor_plan)
    plane = _small()
    plane["vram"]["cards"][0]["engine_expert_plane"] = 101
    add("card-plane-moved", "the card's expert plane moves with the expert ranking: not compared", plane)
    # Placements with no staging region (all_vram keeps every expert resident, layer_offload keeps none): stage is 0 and
    # the requirement is statics + experts + resolved KV (3000 + 100 + 4200 resident, 3000 + 4200 offloaded).
    resident = _small(expert_floor=100, experts=100, stage=0, claimable=7300, kv_resolved=4200)
    add("all-vram-capacity-equal", "all_vram, no staging region: claimable equals statics + experts + KV: admitted",
        _small(expert_floor=100, experts=100, stage=0, claimable=7300, kv_resolved=4200), expected=resident)
    add("all-vram-capacity-one-short", "all_vram: one byte short of that total: refused",
        _small(expert_floor=100, experts=100, stage=0, claimable=7299, kv_resolved=4200), expected=resident)
    add("all-vram-experts-below-floor", "all_vram: a resident expert byte missing is below the floor: refused",
        _small(expert_floor=100, experts=99, stage=0, claimable=7300, kv_resolved=4200), expected=resident)
    offloaded = _small(stage=0, claimable=7200, kv_resolved=4200)
    add("layer-offload-capacity-equal", "layer_offload, no staging region: claimable equals statics + KV: admitted",
        _small(stage=0, claimable=7200, kv_resolved=4200), expected=offloaded)
    add("layer-offload-capacity-one-short", "layer_offload: one byte short: refused",
        _small(stage=0, claimable=7199, kv_resolved=4200), expected=offloaded)
    # An uneven world: cards of different size, plane and unit. KV is one common budget (kv_resolved); capacity is a
    # per-card minimum; plane and unit are per-card stable facts. Per-rank KV is the engine's split, not a plan field.
    cards = [(10000, 100, 10), (6000, 80, 20)]
    uneven = _small(cards=cards)
    add("uneven-cards-admit", "two cards of different capacity, plane and unit, nothing changed: admitted", uneven, expected=uneven)
    add("uneven-cards-second-larger", "the second card has more VRAM live than planned (a minimum): admitted",
        _small(cards=[(10000, 100, 10), (6001, 80, 20)]), expected=uneven)
    add("uneven-cards-second-capacity-short", "the second card has less VRAM live than planned: plan drift naming card 1",
        _small(cards=[(10000, 100, 10), (5999, 80, 20)]), expected=uneven)
    add("uneven-cards-second-plane-moved", "the second card's expert plane moves with the expert ranking: not compared",
        _small(cards=[(10000, 100, 10), (6000, 81, 20)]), expected=uneven)
    add("uneven-cards-second-unit-differs", "the second card's largest expert unit is a stable fact: plan drift naming card 1",
        _small(cards=[(10000, 100, 10), (6000, 80, 21)]), expected=uneven)
    add("uneven-cards-card-count-differs", "a live plan with one card for two planned: plan drift",
        _small(), expected=uneven)
    return out


def vectors() -> dict:
    return {
        "vectors_version": 1,
        "about": "Shared admission vectors for serving manifest v1 spec §5.2 (amendment 5). Generated by "
                 "tools/tests/core/serving_admission_model.py; read by the v1 contract test and rad0011's check test.",
        "vectors": resolver_vectors() + boundary_vectors(),
    }


def render() -> str:
    return json.dumps(vectors(), indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    VECTORS.write_text(render(), encoding="utf-8")
    print(f"wrote {VECTORS}")
