/* HOST-ONLY executed F3 evaluate cases T0–T17 plus bounded log and streaming.
 * API mapping: spec Claim fields are Claim::route (Entry) plus helper/outcome;
 * report A–K are typed Report/ChunkReport/Category fields. Binding owns the
 * by-value snapshot, frozen chunk ranges/sequences and seam context. evaluate
 * receives Lifecycle; Parent owns the sticky latch across passes. BF16 bits
 * only; no native helper, kernel, IPC, device visibility or TP arithmetic proof.
 */
#include "route_sidecar.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>

using namespace r3::route_sidecar;

static unsigned checks;
static void check(bool ok, const char* name) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", name); std::exit(1); }
}

// Protocol identity input, not a router dimension
// (route_sidecar_test.cpp L21-22 precedent).
static const Identity identity{9, 5, 0};

// Canonical snapshot: extent rows x top_k slots. Owner map and id/weight
// patterns are computed from the dimensions (route_sidecar_test.cpp L34-50
// precedent); no assertion anywhere in this file restates a per-route literal.
struct Fixture {
    uint32_t extent, top_k, helpers;
    std::vector<int32_t> ids;
    std::vector<uint16_t> weights;
    std::vector<int32_t> owner;
};
static Fixture make_fixture(uint32_t extent, uint32_t top_k, uint32_t helpers) {
    Fixture fx;
    fx.extent = extent;
    fx.top_k = top_k;
    fx.helpers = helpers;
    const uint32_t experts = 3 * helpers + 2;
    fx.owner.resize(experts);
    for (uint32_t e = 0; e < experts; ++e)
        fx.owner[e] = (e % 4 == 3) ? -1 : int32_t(e % helpers);
    fx.ids.resize(uint64_t(extent) * top_k);
    fx.weights.resize(fx.ids.size());
    for (size_t i = 0; i < fx.ids.size(); ++i) {
        fx.ids[i] = int32_t((i * 5 + i / top_k) % experts);
        fx.weights[i] = uint16_t(0x3c00 + i);
    }
    // Zero-weight pattern: every 4th cell zero (computed, not literal).
    for (size_t i = 0; i < fx.weights.size(); i += 4)
        fx.weights[i] = 0x0000;
    return fx;
}
// Empty-helper variant: an owner map that gives helper 1 no owned expert in
// the pass (spec T10; emptiness must derive to an empty entry, not absence).
static Fixture make_empty_helper_fixture(uint32_t extent, uint32_t top_k) {
    Fixture fx = make_fixture(extent, top_k, 2);
    const std::vector<int32_t> owner{0, 0, -1}; // experts 0,1 -> helper 0; 2 local
    fx.owner = owner;
    for (size_t i = 0; i < fx.ids.size(); ++i)
        fx.ids[i] = int32_t((i * 5 + i / top_k) % owner.size());
    return fx;
}
// Canonical sidecar: a NON-FIRST pass (row_base > 0) so parent/child token
// distinction is non-vacuous (spec T15; F3D L9).
static Sidecar canonical(const Fixture& fx) {
    const Sidecar s = derive(identity, 2 * fx.extent, fx.extent, fx.top_k,
                             fx.ids, fx.weights, fx.owner, fx.helpers);
    check(s.valid, "canonical fixture sidecar derives valid");
    return s;
}

// Fixture-shape assertions (spec section 2 "Fixture construction"): the
// snapshot must yield every property a T-case isolates. These run now, against
// the landed derive() only.
static void fixture_shape() {
    const Fixture fx = make_fixture(6, 2, 2);
    const Sidecar s = canonical(fx);
    const uint32_t rb = 2 * fx.extent;
    check(!s.helpers[0].routes.empty() && !s.helpers[1].routes.empty(),
          "both helpers own cells (T9/T10/T5 isolation)");
    bool zero_in_set = false, local_cell_present = false;
    std::set<uint16_t> nonzero_bits;
    for (const auto& h : s.helpers)
        for (const auto& e : h.routes) {
            if (e.weight_bits == 0x0000) zero_in_set = true;
            else nonzero_bits.insert(e.weight_bits);
            check(e.token >= rb && e.token < rb + fx.extent,
                  "entries hold parent tokens inside the pass interval (L124)");
        }
    for (size_t i = 0; i < fx.ids.size(); ++i)
        if (fx.owner[fx.ids[i]] < 0)
            local_cell_present = true;
    check(local_cell_present, "snapshot contains a local (-1) expert cell");
    check(zero_in_set, "a zero-weight route is in the derived set (T14; L25)");
    check(nonzero_bits.size() >= 2, "at least two distinct nonzero bit patterns (T7a)");
    // T6 isolation: two distinct experts owned by the same helper, with at
    // least one entry of helper 0 (the perturbed claim swaps its expert for
    // the other helper-0-owned expert present in the owner map).
    std::set<int32_t> h0_experts, h1_experts;
    for (uint32_t e = 0; e < fx.owner.size(); ++e)
        if (fx.owner[e] == 0) h0_experts.insert(int32_t(e));
        else if (fx.owner[e] == 1) h1_experts.insert(int32_t(e));
    check(h0_experts.size() >= 2, "two distinct experts owned by helper 0 (T6)");
    check(h1_experts.size() >= 1, "an expert owned by helper 1 (T4/T5)");
    // Empty-helper variant: S'.helpers[1] exists and is empty (derived
    // emptiness, L72-73), helper 0 nonempty, a local cell present.
    const Fixture fx2 = make_empty_helper_fixture(6, 2);
    const Sidecar s2 = derive(identity, 2 * fx2.extent, fx2.extent, fx2.top_k,
                              fx2.ids, fx2.weights, fx2.owner, fx2.helpers);
    check(s2.valid && s2.helpers.size() == 2, "empty-helper variant derives valid");
    check(s2.helpers[1].routes.empty(), "helper 1 owns nothing: empty entry kept (T10)");
    check(!s2.helpers[0].routes.empty(), "helper 0 still owns cells (T10)");
    // Derive-refusal list (spec T16): the full route_sidecar.h L86-93 set,
    // each exercised through the landed derive() so the list is pinned now.
    auto refused = [&](const char* name, const Sidecar& r) {
        check(!r.valid && r.helpers.empty(), name);
    };
    refused("masked (negative) snapshot id refused",
            [] { const Fixture f = make_fixture(6, 2, 2);
                 std::vector<int32_t> ids = f.ids; ids[0] = -1;
                 return derive(identity, 0, f.extent, f.top_k, ids, f.weights, f.owner, f.helpers); }());
    refused("snapshot id past the ownership map refused",
            [] { const Fixture f = make_fixture(6, 2, 2);
                 std::vector<int32_t> ids = f.ids; ids[0] = int32_t(f.owner.size());
                 return derive(identity, 0, f.extent, f.top_k, ids, f.weights, f.owner, f.helpers); }());
    refused("owner value at the helper count refused",
            [] { const Fixture f = make_fixture(6, 2, 2);
                 std::vector<int32_t> owner = f.owner; owner.back() = int32_t(f.helpers);
                 return derive(identity, 0, f.extent, f.top_k, f.ids, f.weights, owner, f.helpers); }());
    refused("ids shorter than extent*top_k refused",
            [] { const Fixture f = make_fixture(6, 2, 2);
                 std::vector<int32_t> ids = f.ids; ids.pop_back();
                 return derive(identity, 0, f.extent, f.top_k, ids, f.weights, f.owner, f.helpers); }());
    refused("top_k zero refused",
            derive(identity, 0, fx.extent, 0, {}, {}, fx.owner, fx.helpers));
    refused("helper count zero refused",
            derive(identity, 0, fx.extent, fx.top_k, fx.ids, fx.weights, fx.owner, 0));
    refused("zero ticket refused",
            derive({0, 5, 0}, 0, fx.extent, fx.top_k, fx.ids, fx.weights, fx.owner, fx.helpers));
    refused("zero epoch refused",
            derive({9, 0, 0}, 0, fx.extent, fx.top_k, fx.ids, fx.weights, fx.owner, fx.helpers));
    refused("generation slot out of range refused (L44-46)",
            derive({9, 5, r3::moe_shm::v26::kGenerationSlots}, 0, fx.extent, fx.top_k, fx.ids, fx.weights, fx.owner, fx.helpers));
    refused("row_base + extent past UINT32_MAX refused",
            [] { const Fixture f = make_fixture(1, 2, 2);
                 return derive(identity, UINT32_MAX, 1, f.top_k,
                               std::vector<int32_t>(f.ids.begin(), f.ids.begin() + f.top_k),
                               std::vector<uint16_t>(f.weights.begin(), f.weights.begin() + f.top_k),
                               f.owner, f.helpers); }());
}

static Binding bind(Sidecar s, bool split = false) {
    std::vector<Plan> plans;
    for (const auto& h : s.helpers) if (!h.routes.empty()) {
        uint32_t n = split ? s.extent : 1;
        for (uint32_t i = 0; i < n; ++i)
            plans.push_back({h.helper,i,s.row_base + (split ? i : 0),split ? 1 : s.extent,
                h.helper,h.helper,uint64_t(h.helper + 1) * (s.extent + 1) + i});
    }
    return Binding(std::move(s),{3,1,1},std::move(plans));
}
static Binding canonical_binding(bool split = false) { return bind(canonical(make_fixture(6,2,2)),split); }
static std::vector<Chunk> observed(const Binding& b) {
    std::vector<Chunk> cs;
    for (const auto& p : b.plans()) {
        ClaimLog log(b,p);
        for (const auto& e : b.sidecar().helpers[p.helper].routes)
            if (e.token >= p.row_base && e.token < uint64_t(p.row_base) + p.extent)
                check(log.append({e,p.helper}),"valid bounded attempt retained");
        log.seal(log.snapshot().claims.size(),true);
        cs.push_back(log.snapshot());
    }
    return cs;
}
static Evaluation eval(const Binding& b, const std::vector<Chunk>& c, Mode m = Mode::final_union, Lifecycle l = {}) {
    return evaluate(b,c,m,l,b.sidecar().top_k);
}
static Key first_key(const std::vector<Chunk>& cs) { return key(cs.front().claims.front().route); }
static void exact(const std::vector<Key>& got, Key k, const char* msg) { check(got == std::vector<Key>{k},msg); }
static void report_check(const Binding& b, const Evaluation& e, const char* reason) {
    const auto& r = e.report;
    check(r.reason == reason,"report A exact reason");
    check(r.stage == "final-union" || r.stage == "chunk-validation" || r.stage == "input-validation","report A stage");
    check(same_identity(r.identity,b.sidecar().identity) && r.context == b.context(),"report B identity and seam context");
    check(r.row_base == b.sidecar().row_base && r.extent == b.sidecar().extent,"report E parent geometry");
    check(!r.authorized && r.fault && e.refused && !e.verdict.pending,"report H/I refusal fault no reader");
    for (const auto& c : r.chunks) {
        check(c.expected.helper < b.sidecar().helpers.size(),"report C helper");
        check(c.expected.sequence != 0,"report D expected frozen sequence");
        check(c.observed.claims.empty(),"report K contains no payload vector");
    }
    auto text = r.render();
    check(text.find('/') == std::string::npos && text.find("payload") == std::string::npos,"report K no paths or payload");
    check(text.find("ticket=") != std::string::npos && text.find("authorized=0") != std::string::npos,"rendered B/I fields");
}
static void t0_accept_complete() {
    auto b = canonical_binding(); auto cs = observed(b);
    auto e = eval(b,cs);
    check(e.verdict.complete() && !e.refused && e.report.authorized,"T0 complete union authorized");
    check(e.report.keys.empty() && !e.verdict.stale && !e.verdict.cancelled && !e.verdict.invalid && !e.verdict.pending,"T0 no failure fields");
    for (const auto& c : cs) {
        auto one = eval(b,{c},Mode::chunk);
        check(one.verdict.complete() && one.report.authorized,"T0 helper scoped reader gate");
    }
    for (const auto& r : e.report.chunks)
        check(r.expected_count == r.claimed_count && r.claimed_count == r.observed.declared_count && r.observed.done,"T0 F counts/H done");
}
static void t1_missing_single_slot_all_keys() {
    auto b = canonical_binding(); auto full = observed(b); size_t omissions = 0;
    for (size_t h = 0; h < full.size(); ++h) for (size_t i = 0; i < full[h].claims.size(); ++i) {
        auto cs = full; auto k = key(cs[h].claims[i].route);
        cs[h].claims.erase(cs[h].claims.begin()+i); --cs[h].declared_count; --cs[h].attempted;
        auto e = eval(b,cs); exact(e.verdict.missing,k,"T1 every single omission exact missing key");
        check(e.verdict.invalid && e.report.keys.at("missing").total == 1,"T1 count invalid exact total");
        check(e.report.chunks[h].expected_count == full[h].claims.size() && e.report.chunks[h].claimed_count+1 == full[h].claims.size(),"T1 report F expected/claimed");
        report_check(b,e,"completed-but-incomplete"); ++omissions;
    }
    size_t count = 0; for (const auto& h : b.sidecar().helpers) count += h.routes.size();
    check(omissions == count && count > 0,"T1 all derived keys iterated");
}
static void t2_missing_while_live() {
    auto b = canonical_binding(); auto c = observed(b).front(); auto k = key(c.claims.back().route);
    c.claims.pop_back(); --c.declared_count; --c.attempted; c.done = false; c.sealed = false;
    Parent parent(b.sidecar().identity,{b});
    auto e = parent.gate(0,{c},Mode::chunk,{},b.sidecar().top_k);
    exact(e.verdict.missing,k,"T2 pending missing key");
    check(e.verdict.pending && !e.refused && !e.report.authorized && !parent.failed(),"T2 live unfinished waits without latch");
    check(e.report.reason == "pending-while-live" && !e.report.fault,"T2 pending diagnostics");
    c.done = c.sealed = true;
    e = parent.gate(0,{c},Mode::chunk,{},b.sidecar().top_k);
    check(e.refused && parent.failed(),"T2 done transition latches");
    report_check(b,e,"completed-but-incomplete");
}
static void t3_duplicate() {
    auto b = canonical_binding(); auto cs = observed(b); auto k = first_key(cs);
    cs[0].claims.push_back(cs[0].claims.front()); ++cs[0].declared_count; ++cs[0].attempted;
    for (auto outcome : {Outcome::accepted,Outcome::duplicate_cas}) {
        cs[0].claims.back().outcome = outcome;
        auto e = eval(b,cs); exact(e.verdict.duplicate,k,"T3 successful or failed duplicate retained");
        check(e.verdict.invalid && e.report.keys.at("duplicate").total == 1,"T3 duplicate count diagnostic");
        report_check(b,e,"duplicate-claim");
    }
}
static void t4_unexpected() {
    auto b = canonical_binding(); auto cs = observed(b); auto extra = cs.back().claims.front(); extra.helper = cs[0].helper;
    cs[0].claims.push_back(extra); ++cs[0].declared_count; ++cs[0].attempted;
    auto e = eval(b,cs); exact(e.verdict.unexpected,key(extra.route),"T4 unexpected exact key");
    check(e.verdict.invalid,"T4 three way counts disagree"); report_check(b,e,"unexpected-claim");
}
static void t5_wrong_helper() {
    auto b = canonical_binding(); auto cs = observed(b); cs[0].claims[0].helper = cs.back().helper;
    auto e = eval(b,cs); exact(e.verdict.wrong_helper,first_key(cs),"T5 wrong helper exact key");
    check(e.verdict.missing.empty(),"T5 claimed key not reclassified missing");
    check(e.report.keys.at("wrong-helper").samples.front().observed_helper == cs.back().helper,"T5 report observed helper tag");
    report_check(b,e,"wrong-helper");
}
static void t6_wrong_expert() {
    auto fx = make_fixture(6,2,2); auto b = bind(canonical(fx)); auto cs = observed(b);
    auto old = cs[0].claims[0].route.expert;
    for (size_t i = 0; i < fx.owner.size(); ++i) if (fx.owner[i] == int(cs[0].helper) && int(i) != old) {
        cs[0].claims[0].route.expert = i; break;
    }
    auto e = eval(b,cs); exact(e.verdict.wrong_expert,first_key(cs),"T6 same owner wrong expert");
    const auto& pair = e.report.keys.at("wrong-expert").samples.front();
    check(pair.expected_expert == old && pair.observed_expert == cs[0].claims[0].route.expert,"T6 report exact expert pair");
    report_check(b,e,"wrong-expert");
}
static void t7_wrong_weight_bits() {
    auto b = canonical_binding(); auto full = observed(b);
    size_t changed = 0;
    for (size_t h = 0; h < full.size(); ++h) for (size_t i = 0; i < full[h].claims.size(); ++i) {
        const auto& old = full[h].claims[i].route;
        for (const auto& other : full) for (const auto& a : other.claims) if (a.route.weight_bits != old.weight_bits) {
            auto cs = full; cs[h].claims[i].route.weight_bits = a.route.weight_bits;
            auto e = eval(b,cs); exact(e.verdict.wrong_weight,key(old),"T7 bitwise mismatch exact key");
            const auto& pair = e.report.keys.at("wrong-weight").samples.front();
            check(pair.expected_bits == old.weight_bits && pair.observed_bits == a.route.weight_bits,"T7 report J exact bits including zero");
            report_check(b,e,"wrong-weight-bits"); ++changed;
        }
    }
    check(changed > 0,"T7 all differing snapshot patterns exercised");
}
static void t8_count_disagreement() {
    auto b = canonical_binding(); auto full = observed(b);
    for (int delta : {-1,1}) {
        auto cs = full; cs[0].declared_count += delta; auto e = eval(b,cs);
        check(e.verdict.invalid && e.report.keys.empty(),"T8 count only failure no membership error");
        check(e.report.chunks[0].observed.declared_count == cs[0].declared_count && e.report.chunks[0].claimed_count == full[0].claims.size(),"T8 report declared and claimed independent");
        report_check(b,e,"count-disagreement");
    }
}
static void t9_whole_helper_omission() {
    auto b = canonical_binding(); auto cs = observed(b); auto omitted = cs.front(); cs.erase(cs.begin());
    auto e = eval(b,cs); std::vector<Key> want;
    for (const auto& a : omitted.claims) want.push_back(key(a.route));
    check(e.verdict.missing == want && !e.verdict.pending,"T9 absent nonempty helper terminal missing entire set");
    check(e.report.keys.at("missing").total == want.size() && e.report.keys.at("missing").samples.size() == std::min(want.size(),size_t(b.sidecar().top_k)),"T9 exact totals bounded samples");
    const auto& absent = e.report.chunks.back();
    check(!absent.present && absent.observed.sequence == 0 && absent.expected.sequence == omitted.sequence && absent.expected_count == want.size(),"T9 D/F absent vs frozen sequence/count");
    report_check(b,e,"completed-but-incomplete");
}
static void t10_empty_helper_only_if_expected_empty() {
    auto b = bind(canonical(make_empty_helper_fixture(6,2))); auto cs = observed(b);
    check(b.sidecar().helpers.back().routes.empty() && cs.size()+1 == b.sidecar().helpers.size(),"T10 derived empty helper silent");
    check(eval(b,cs).verdict.complete(),"T10 silent expected empty accepted without ACK");
    auto extra = cs[0]; extra.helper = b.sidecar().helpers.back().helper; extra.claims.resize(1); extra.declared_count = extra.attempted = 1;
    cs.push_back(extra); auto e = eval(b,cs);
    exact(e.verdict.unexpected,key(extra.claims[0].route),"T10 nonempty arrival for empty helper unexpected");
    check(e.refused && !e.report.authorized,"T10 empty helper never excuses claims");
    cs = observed(b); cs[0].claims.clear(); cs[0].declared_count = cs[0].attempted = 0;
    e = eval(b,cs); check(e.refused && e.verdict.missing.size() == b.sidecar().helpers[0].routes.size(),"T10 zero count for nonempty expected refused");
}
static void t11_stale_identity() {
    auto b = canonical_binding(); auto full = observed(b);
    for (unsigned field = 0; field < 14; ++field) {
        auto cs = full; auto& c = cs[0];
        switch(field) {
            case 0: ++c.identity.ticket; break; case 1: ++c.identity.epoch; break;
            case 2: c.identity.generation_slot = (c.identity.generation_slot+1)%r3::moe_shm::v26::kGenerationSlots; break;
            case 3: ++c.sequence; break; case 4: c.identity.ticket = 0; break; case 5: c.identity.epoch = 0; break;
            case 6: c.identity.generation_slot = r3::moe_shm::v26::kGenerationSlots; break;
            case 7: ++c.lane; break; case 8: ++c.ring_slot; break; case 9: ++c.context.layer; break;
            case 10: ++c.context.rank; break; case 11: ++c.context.consumer; break;
            case 12: ++c.row_base; break; case 13: ++c.extent; break;
        }
        auto e = eval(b,cs); check(e.verdict.stale,"T11 each frozen envelope field checked");
        check(e.report.chunks[0].observed.identity.ticket == c.identity.ticket && e.report.chunks[0].observed.sequence == c.sequence,"T11 observed metadata retained");
        report_check(b,e,"identity-mismatch");
    }
}
static void t12_replayed() {
    auto b = canonical_binding(); auto cs = observed(b); cs.push_back(cs.front());
    auto e = eval(b,cs); check(e.verdict.stale && !e.verdict.duplicate.empty(),"T12 duplicate chunk replay refused");
    report_check(b,e,"replay");
    auto s = b.sidecar(); ++s.identity.ticket; ++s.identity.epoch; auto fresh = bind(s);
    e = eval(fresh,observed(b)); check(e.verdict.stale && e.refused,"T12 old completion cannot satisfy new admission");
    check(eval(fresh,observed(fresh)).verdict.complete(),"T12 new identity new binding succeeds");
}
static void t13_cancelled() {
    auto b = canonical_binding(); auto cs = observed(b); Parent p(b.sidecar().identity,{b});
    auto e = p.gate(0,cs,Mode::final_union,{true,true,false},b.sidecar().top_k);
    check(e.verdict.cancelled && p.failed() && !p.deliverable(),"T13 cancellation latches outside stateless evaluator");
    report_check(b,e,"cancellation");
    e = p.gate(0,cs,Mode::final_union,{},b.sidecar().top_k);
    check(e.refused && !e.verdict.complete() && !p.deliverable(),"T13 later complete cannot clear cancelled parent");
}
static void t14_zero_weight_routes() {
    auto b = canonical_binding(); auto cs = observed(b); size_t zero = 0;
    for (const auto& c : cs) for (const auto& a : c.claims) if (!a.route.weight_bits) ++zero;
    check(zero > 0 && eval(b,cs).verdict.complete(),"T14 zero routes retained and accepted");
    // T1 and T7 iterate all keys/patterns including these zero entries.
    auto s = b.sidecar();
    for (auto& h : s.helpers) for (auto& a : h.routes) a.weight_bits = uint16_t(1u << 15);
    auto signed_zero = bind(s); auto signed_cs = observed(signed_zero);
    signed_cs[0].claims[0].route.weight_bits = 0;
    check(!eval(signed_zero,signed_cs).verdict.wrong_weight.empty(),"T14 signed zero distinct exact bits");
}
static void t15_parent_token_space() {
    auto b = canonical_binding(); auto full = observed(b);
    for (auto token : {b.sidecar().row_base-1,b.sidecar().row_base+b.sidecar().extent}) {
        auto cs = full; auto old = first_key(cs); cs[0].claims[0].route.token = token;
        auto e = eval(b,cs); exact(e.verdict.unexpected,key(cs[0].claims[0].route),"T15 out of pass key reported");
        exact(e.verdict.missing,old,"T15 parent key missing no local normalization on observation");
        check(e.report.keys.at("unexpected").samples[0].key.token == token,"T15 report parent coordinates");
        report_check(b,e,"unexpected-claim");
    }
}
static void t16_invalid_sidecar() {
    auto b = canonical_binding(); auto s = b.sidecar(); s.valid = false; s.helpers.clear();
    auto invalid = bind(s); auto e = eval(invalid,{});
    check(e.verdict.invalid && e.report.stage == "input-validation" && e.report.chunks.empty(),"T16 invalid sidecar never dereferenced");
    report_check(invalid,e,"invalid-snapshot");
    auto plans = b.plans(); plans[0].sequence = 0;
    check(!Binding(b.sidecar(),b.context(),plans).valid(),"T16 zero frozen sequence refused");
    plans = b.plans(); ++plans[0].row_base;
    check(!Binding(b.sidecar(),b.context(),plans).valid(),"T16 frozen range gap/overflow refused");
}
static void t17_latch_persistence() {
    auto b = canonical_binding(); auto cs = observed(b); Parent p(b.sidecar().identity,{b});
    cs[0].claims.pop_back(); --cs[0].declared_count; --cs[0].attempted;
    auto bad = p.gate(0,cs,Mode::final_union,{},b.sidecar().top_k);
    check(p.failed() && !p.deliverable() && bad.refused,"T17 first fault sticky");
    auto first = p.failures().front().report.render();
    for (unsigned i = 0; i < b.sidecar().extent; ++i)
        check(p.gate(0,observed(b),Mode::final_union,{},b.sidecar().top_k).refused,"T17 corrected poll remains refused");
    check(p.failures().size() == 1 && p.failures().front().report.render() == first,"T17 failed evidence retained bounded across polling");
    auto s = b.sidecar(); ++s.identity.ticket; auto fresh = bind(s); Parent recovery(s.identity,{fresh});
    check(recovery.gate(0,observed(fresh),Mode::final_union,{},s.top_k).verdict.complete() && recovery.deliverable(),"T17 fresh admission recovery control");
}
static void log_and_streaming() {
    auto b = canonical_binding(true); auto cs = observed(b);
    check(b.valid() && cs.size() > b.sidecar().helpers.size(),"split frozen coverage admitted");
    Parent p(b.sidecar().identity,{b});
    check(!p.deliverable(),"no partial delivery before any gate");
    for (const auto& c : cs) {
        auto e = p.gate(0,{c},Mode::chunk,{},b.sidecar().top_k);
        check(e.verdict.complete() && e.report.authorized && e.report.any_reader,"split each chunk independently authorizes scoped reader");
        check(!p.deliverable(),"streaming scratch never authorizes final delivery");
    }
    auto poll = p.gate(0,{cs.front()},Mode::chunk,{},b.sidecar().top_k);
    check(poll.verdict.complete() && !poll.report.authorized,"same sealed chunk poll stable without second reader authorization");
    check(p.gate(0,cs,Mode::final_union,{},b.sidecar().top_k).verdict.complete() && p.deliverable(),"split final union permits delivery");
    auto final_poll = p.gate(0,cs,Mode::final_union,{},b.sidecar().top_k);
    check(final_poll.verdict.complete() && !final_poll.report.authorized && p.deliverable(),"same final poll stable without duplicate authorization");
    Parent poisoned(b.sidecar().identity,{b});
    check(poisoned.gate(0,{cs.front()},Mode::chunk,{},b.sidecar().top_k).verdict.complete(),"valid early scratch read");
    auto omitted = cs; omitted.pop_back();
    auto fail = poisoned.gate(0,omitted,Mode::final_union,{},b.sidecar().top_k);
    check(fail.refused && fail.report.any_reader && !poisoned.deliverable(),"late failure poisons already read scratch no delivery");
    check(poisoned.gate(0,cs,Mode::final_union,{},b.sidecar().top_k).refused,"tail correction cannot clear parent");
    for (auto outcome : {Outcome::duplicate_cas,Outcome::bounds,Outcome::weight,Outcome::completion,Outcome::stale,Outcome::replay,Outcome::count,Outcome::invalid}) {
        const auto& plan = b.plans().front(); ClaimLog log(b,plan);
        auto a = cs.front().claims.front(); a.outcome = outcome;
        check(log.append(a) && !log.snapshot().claims.empty() && log.snapshot().claims.front().outcome == outcome,"every failure outcome retained at mark seam");
        log.seal(1,true); auto e = eval(b,{log.snapshot()},Mode::chunk);
        check(e.refused && e.verdict.invalid,"failed attempt cannot authorize reader");
    }
    ClaimLog log(b,b.plans().front()); auto a = cs.front().claims.front();
    check(log.capacity() == uint64_t(b.plans().front().extent)*b.sidecar().top_k,"attempt bound derived from frozen dense geometry");
    for (uint64_t i = 0; i < log.capacity(); ++i) { a.outcome = i ? Outcome::duplicate_cas : Outcome::accepted; check(log.append(a),"bounded attempts including failed CAS kept"); }
    check(!log.append(a) && log.snapshot().overflow && log.snapshot().attempted == log.capacity()+1,"overflow exact attempt total retained");
    log.seal(log.snapshot().attempted,true);
    auto e = eval(b,{log.snapshot()},Mode::chunk);
    check(e.refused && e.verdict.invalid && e.report.reason == "claim-log-overflow","overflow never authorizes reader");
    check(log.snapshot().claims.size() == log.capacity() && !log.append(a) && log.snapshot().overflow,"sealed sweep rejects new attempt without overwriting retained log");
    ClaimLog forged(b,Plan{b.plans()[0].helper,b.plans()[0].index,b.plans()[0].row_base,
        UINT32_MAX,b.plans()[0].lane,b.plans()[0].ring_slot,b.plans()[0].sequence});
    check(forged.capacity() == 0 && !forged.append(a) && forged.snapshot().overflow,"unbound log range cannot allocate or append");
    Parent overflow_parent(b.sidecar().identity,{b});
    check(overflow_parent.gate(0,{log.snapshot()},Mode::chunk,{},b.sidecar().top_k).refused && overflow_parent.failed(),"log overflow latches parent");
    check(overflow_parent.gate(0,cs,Mode::final_union,{},b.sidecar().top_k).refused,"corrected overflow sweep never recovers in place");
    check(poisoned.failures().front().report.any_reader,"retained failure records prior reader authorization");
    auto replay = p.gate(0,{cs.front()},Mode::chunk,{},b.sidecar().top_k);
    check(replay.refused && replay.verdict.stale && !p.deliverable(),"new sweep after final union is replay and poisons delivery");
    auto absent = eval(b,{},Mode::chunk);
    check(absent.verdict.pending && !absent.refused && !absent.report.authorized,"absent chunk while live waits without reader");
    check(eval(b,{},Mode::chunk,{false,false,false}).refused,"absent chunk after lifecycle end refuses");
    Parent invalid_pass(b.sidecar().identity,{b});
    auto bad_pass = invalid_pass.gate(b.sidecar().extent,{},Mode::chunk,{},b.sidecar().top_k);
    check(bad_pass.refused && bad_pass.report.fault && bad_pass.report.reason == "invalid-pass" && !invalid_pass.failures().empty(),"invalid pass retains typed failure envelope");
    auto unfinished = cs.front(); unfinished.done = false; unfinished.sealed = false;
    auto dead = eval(b,{unfinished},Mode::chunk,{false,false,false});
    check(dead.refused && !dead.verdict.pending,"unfinished nonlive request is failure not unbounded wait");
    unfinished.declared_count = UINT64_MAX;
    auto huge = eval(b,{unfinished},Mode::chunk);
    check(huge.refused && huge.verdict.invalid && !huge.verdict.pending,"live count outside frozen capacity refused");
    auto unsealed = cs.front(); unsealed.sealed = false;
    check(eval(b,{unsealed},Mode::chunk).refused,"done but unsealed log never authorizes");
    auto full = canonical_binding(); auto frozen = observed(full); auto original = full.sidecar();
    original.helpers[0].routes.clear(); original.identity.ticket++;
    check(eval(full,frozen).verdict.complete(),"binding owns snapshot independent of mutable source");
    auto second_s = full.sidecar(); second_s.row_base += second_s.extent;
    for (auto& h : second_s.helpers) for (auto& x : h.routes) x.token += second_s.extent;
    auto second = bind(second_s); Parent multi(full.sidecar().identity,{full,second});
    check(multi.gate(0,frozen,Mode::final_union,{},full.sidecar().top_k).verdict.complete() && !multi.deliverable(),"all parent passes required before delivery");
    auto broken = observed(second); broken[0].claims[0].route.weight_bits++;
    check(multi.gate(1,broken,Mode::final_union,{},second_s.top_k).refused && multi.failed(),"different pass fault latches parent");
    check(multi.gate(0,frozen,Mode::final_union,{},full.sidecar().top_k).refused && !multi.deliverable(),"parent failure spans every pass");
    for (uint32_t slot = 0; slot < r3::moe_shm::v26::kGenerationSlots; ++slot) {
        auto id = identity; id.generation_slot = slot; check(identity_valid(id),"generation slots admitted by owning wire bound");
    }
    auto id = identity; id.generation_slot = r3::moe_shm::v26::kGenerationSlots;
    check(!identity_valid(id),"owning generation slot bound rejected");
    auto plans = b.plans(); plans[1].row_base = plans[0].row_base;
    check(!Binding(b.sidecar(),b.context(),plans).valid(),"split overlap refused at freeze");
    plans = b.plans(); plans[1].sequence = plans[0].sequence;
    check(!Binding(b.sidecar(),b.context(),plans).valid(),"split repeated frozen sequence refused");
    plans = b.plans(); plans.erase(plans.begin());
    check(!Binding(b.sidecar(),b.context(),plans).valid(),"split gap refused at freeze");
    // Wrong-first/valid-last and valid-first/wrong-last remain failures.
    for (bool wrong_first : {false,true}) {
        auto c = frozen[0]; auto repeated = c.claims[0]; repeated.route.weight_bits++;
        if (wrong_first) c.claims.insert(c.claims.begin(),repeated); else c.claims.push_back(repeated);
        ++c.attempted; ++c.declared_count;
        auto verdict = eval(full,{c},Mode::chunk).verdict;
        check(!verdict.duplicate.empty() && !verdict.wrong_weight.empty(),"failed attempt cannot be hidden by later valid duplicate");
    }
}
int main() {
    fixture_shape();
    t0_accept_complete(); t1_missing_single_slot_all_keys(); t2_missing_while_live(); t3_duplicate();
    t4_unexpected(); t5_wrong_helper(); t6_wrong_expert(); t7_wrong_weight_bits(); t8_count_disagreement();
    t9_whole_helper_omission(); t10_empty_helper_only_if_expected_empty(); t11_stale_identity();
    t12_replayed(); t13_cancelled(); t14_zero_weight_routes(); t15_parent_token_space();
    t16_invalid_sidecar(); t17_latch_persistence(); log_and_streaming();
    std::printf("F3 host evaluate/log/latch: %u checks passed; no native/device proof\n",checks);
}
