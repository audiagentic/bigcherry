/* HOST-ONLY: the F3 expected-route sidecar, host component (PROPOSED).
 *
 * The frozen expectation of docs/design/f3-native-route-completeness.md: at
 * the engine handoff, BEFORE the publish operation masks local ids and BEFORE
 * any fused inject replaces weights, the original router ids and exact BF16
 * weight bits are snapshotted per ticket/epoch/generation and each helper's
 * expected (parent token, slot, expert, weight bits) set is derived from that
 * snapshot and the ownership map -- independently of the Route records,
 * route_count, sorted offsets or rmask the publish produces. A helper whose
 * set is empty here is the only helper that may present an empty or absent
 * result; a helper omitted while its set is not empty is a protocol failure
 * (checked by the host evaluator below). The ticket id identity binding lives in the sidecar, not in a
 * Request wire extension.
 *
 * Differences from the specification model mailbox_route_expected.h, on
 * purpose: one Sidecar holds EVERY helper's set at once (the model derives
 * one helper per call), each entry records the snapshot expert (the model's
 * Route has no expert field; a claim must match the snapshot expert owned by
 * the helper), and tokens are PARENT tokens: the local pass row t is
 * normalised to row_base + t by the pass row_base/extent, so a sidecar for a
 * non-first pass is directly comparable to the parent ticket's rows.
 *
 * Production does NOT call this header yet; it is no kernel, no wire record,
 * no atomicity, visibility or device proof. Zero weights are routes (kept,
 * with their exact bits); masked (negative or out-of-range) snapshot ids are
 * invalid dimensions, refused, never derived from.
 */
#pragma once
#include "moe_remote_shm.h"
#include <algorithm>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <climits>
#include <cstdint>
#include <vector>

namespace r3 { namespace route_sidecar {

// Per ticket/epoch/generation: the identity the sidecar is frozen for.
// A zero ticket or epoch, or an out-of-range generation slot, is an invalid
// identity (the binding would prove nothing).
struct Identity {
    uint64_t ticket;
    uint32_t epoch;
    uint32_t generation_slot;
};
inline bool identity_valid(const Identity& i) {
    return i.ticket != 0 && i.epoch != 0 && i.generation_slot < moe_shm::v26::kGenerationSlots;
}

// One expected route of one helper. token is the PARENT token (row_base
// already applied), slot the top-k slot, expert the snapshot expert (not the
// post-mask id), weight_bits the exact BF16 bits; 0x0000 is a kept route.
struct Entry {
    uint32_t token;
    uint32_t slot;
    int32_t expert;
    uint16_t weight_bits;
    bool operator==(const Entry& b) const {
        return token == b.token && slot == b.slot && expert == b.expert &&
            weight_bits == b.weight_bits;
    }
};

// One helper's expected set. routes is (token, slot)-ascending: derive scans
// the dense snapshot row-major and filters per helper, so each helper's list
// is a subsequence of that scan.
struct Helper {
    uint32_t helper; // index; equals the position in Sidecar::helpers
    std::vector<Entry> routes;
};

// The immutable sidecar. valid==false means the snapshot or its dimensions
// were refused: helpers is empty and must not be read. When valid, helpers
// has exactly the derived count of helpers -- a helper owning nothing keeps
// an (empty) entry, so emptiness is a derived fact, not an absence.
struct Sidecar {
    Identity identity;
    uint32_t row_base = 0; // parent token of the local pass's first row
    uint32_t extent = 0;   // local pass rows; parent rows [row_base, row_base + extent)
    uint32_t top_k = 0;
    bool valid = true;
    std::vector<Helper> helpers;
};

// Derive the sidecar of one pass. ids and weights are the PRE-MASK dense
// router snapshot: extent * top_k entries, row-major (local row t, slot s at
// t * top_k + s). owner[expert] is the owning helper or -1 (local).
// Refused (valid==false, no helpers): invalid identity; zero helpers or
// top_k; empty ownership map; ids/weights shorter or longer than the dense
// shape; any owner value outside [-1, helpers); any snapshot id negative or
// past the ownership map (a masked snapshot); row_base + extent past a
// parent token. Nothing else is inferred: every dense cell whose expert is
// helper-owned becomes exactly one Entry in that helper's set, zero weights
// included, token normalised to row_base + t. Identical inputs always derive
// an identical Sidecar (same sets, same order).
inline Sidecar derive(const Identity& identity, uint32_t row_base, uint32_t extent,
                      uint32_t top_k, const std::vector<int32_t>& ids,
                      const std::vector<uint16_t>& weights,
                      const std::vector<int32_t>& owner, uint32_t helpers) {
    Sidecar s;
    s.identity = identity;
    s.row_base = row_base;
    s.extent = extent;
    s.top_k = top_k;
    const uint64_t cells = uint64_t(extent) * top_k;
    bool ok = identity_valid(identity) && helpers != 0 && top_k != 0 && !owner.empty() &&
        uint64_t(row_base) + extent <= uint64_t(UINT32_MAX) &&
        ids.size() == cells && weights.size() == ids.size();
    for (const int32_t h : owner)
        ok = ok && (h == -1 || (h >= 0 && uint64_t(h) < helpers));
    for (const int32_t id : ids)
        ok = ok && (id >= 0 && uint64_t(id) < owner.size());
    if (!ok) {
        s.valid = false;
        return s;
    }
    s.helpers.resize(helpers);
    for (uint32_t h = 0; h < helpers; ++h)
        s.helpers[h].helper = h;
    for (uint32_t t = 0; t < extent; ++t)
        for (uint32_t slot = 0; slot < top_k; ++slot) {
            const auto at = uint64_t(t) * top_k + slot;
            const int32_t expert = ids[at];
            const int32_t h = owner[expert];
            if (h < 0) continue; // local expert: no helper route
            s.helpers[h].routes.push_back(Entry{row_base + t, slot, expert, weights[at]});
        }
    return s;
}

struct Key {
    uint32_t token, slot;
    bool operator<(const Key& b) const { return token < b.token || (token == b.token && slot < b.slot); }
    bool operator==(const Key& b) const { return token == b.token && slot == b.slot; }
};
inline Key key(const Entry& e) { return {e.token, e.slot}; }
inline bool same_identity(const Identity& a, const Identity& b) {
    return identity_valid(a) && identity_valid(b) && a.ticket == b.ticket &&
        a.epoch == b.epoch && a.generation_slot == b.generation_slot;
}
struct Context { uint32_t layer = 0, rank = 0, consumer = 0; };
inline bool operator==(const Context& a, const Context& b) {
    return a.layer == b.layer && a.rank == b.rank && a.consumer == b.consumer;
}
// Frozen BEFORE release, never reconstructed from published sequences. Ranges
// are parent rows; every nonempty helper must have contiguous full pass coverage.
struct Plan {
    uint32_t helper, index, row_base, extent, lane, ring_slot;
    uint64_t sequence;
};
class Binding {
    Sidecar sidecar_;
    Context context_;
    std::vector<Plan> plans_;
    bool valid_;
public:
    Binding(Sidecar sidecar, Context context, std::vector<Plan> plans)
        : sidecar_(std::move(sidecar)), context_(context), plans_(std::move(plans)), valid_(sidecar_.valid) {
        const auto& s = sidecar_;
        std::set<std::pair<uint32_t, uint32_t>> indices;
        std::set<std::pair<uint32_t, uint64_t>> sequences;
        for (const auto& p : plans_) {
            if (p.helper >= s.helpers.size() || !p.sequence || !p.extent ||
                p.row_base < s.row_base || uint64_t(p.row_base) + p.extent > uint64_t(s.row_base) + s.extent ||
                !indices.insert({p.helper, p.index}).second ||
                !sequences.insert({p.helper,p.sequence}).second) valid_ = false;
        }
        for (const auto& h : s.helpers) {
            std::vector<Plan> ranges;
            for (const auto& p : plans_) if (p.helper == h.helper) ranges.push_back(p);
            std::sort(ranges.begin(), ranges.end(), [](const Plan& a, const Plan& b) { return a.row_base < b.row_base; });
            uint64_t end = s.row_base;
            for (const auto& p : ranges) {
                if (p.row_base != end) valid_ = false;
                end = uint64_t(p.row_base) + p.extent;
            }
            // Empty whole helper is silent: no invented empty Request/ACK.
            if (h.routes.empty()) { if (!ranges.empty()) valid_ = false; }
            else if (end != uint64_t(s.row_base) + s.extent) valid_ = false;
        }
    }
    bool valid() const { return valid_; }
    const Sidecar& sidecar() const { return sidecar_; }
    const Context& context() const { return context_; }
    const std::vector<Plan>& plans() const { return plans_; }
};

enum class Outcome { accepted, duplicate_cas, bounds, weight, completion, stale, replay, count, invalid };
struct Claim { Entry route; uint32_t helper; Outcome outcome = Outcome::accepted; };
struct Chunk {
    uint32_t helper = 0, index = 0;
    Identity identity{};
    uint64_t sequence = 0;
    uint32_t row_base = 0, extent = 0, lane = 0, ring_slot = 0;
    Context context{};
    uint64_t declared_count = 0, attempted = 0;
    bool done = false, sealed = false, overflow = false;
    std::vector<Claim> claims;
};
// Serial host sweep owner, not a concurrent/device logging primitive. Capacity
// is the frozen chunk's dense router-cell bound, not an expected-success count.
// All bounded attempts, including failed CAS, survive; overflow preserves totals.
class ClaimLog {
    Chunk chunk_;
    uint64_t capacity_;
public:
    ClaimLog(const Binding& b, const Plan& p) : capacity_(uint64_t(p.extent) * b.sidecar().top_k) {
        chunk_.helper = p.helper; chunk_.index = p.index; chunk_.identity = b.sidecar().identity;
        chunk_.sequence = p.sequence; chunk_.row_base = p.row_base; chunk_.extent = p.extent;
        chunk_.lane = p.lane; chunk_.ring_slot = p.ring_slot; chunk_.context = b.context();
        bool found = false;
        for (const auto& expected : b.plans())
            if (expected.helper == p.helper && expected.index == p.index && expected.row_base == p.row_base &&
                expected.extent == p.extent && expected.sequence == p.sequence && expected.lane == p.lane &&
                expected.ring_slot == p.ring_slot) found = true;
        if (!b.valid() || !found) { capacity_ = 0; chunk_.overflow = true; }
    }
    bool append(Claim claim) {
        if (chunk_.attempted != UINT64_MAX) ++chunk_.attempted;
        else chunk_.overflow = true;
        if (chunk_.sealed || chunk_.claims.size() >= capacity_) { chunk_.overflow = true; return false; }
        chunk_.claims.push_back(claim);
        return true;
    }
    void seal(uint64_t declared, bool done) {
        if (chunk_.sealed) chunk_.overflow = true; // a new sweep cannot replace the old evidence
        chunk_.declared_count = declared; chunk_.done = done; chunk_.sealed = true;
    }
    const Chunk& snapshot() const { return chunk_; }
    uint64_t capacity() const { return capacity_; }
};
struct Verdict {
    std::vector<Key> missing, duplicate, unexpected, wrong_helper, wrong_weight, wrong_expert;
    bool stale = false, cancelled = false, invalid = false, pending = false;
    bool complete() const {
        return missing.empty() && duplicate.empty() && unexpected.empty() && wrong_helper.empty() &&
            wrong_weight.empty() && wrong_expert.empty() && !stale && !cancelled && !invalid && !pending;
    }
};
// Diagnostics contain only typed metadata, never payloads, paths or caller text.
// Samples bounded independently from exact category totals. Caller selects the
// sample bound from its diagnostic budget, rather than a hidden magic number.
struct Sample { Key key; int32_t expected_expert, observed_expert; uint16_t expected_bits, observed_bits; uint32_t observed_helper; };
struct Category { uint64_t total = 0; std::vector<Sample> samples; };
struct ChunkReport {
    Plan expected{};
    Chunk observed{}; // claims stripped when constructing report
    uint64_t expected_count = 0, claimed_count = 0;
    bool present = false;
};
struct Report {
    Identity identity{};
    Context context{};
    uint32_t row_base = 0, extent = 0;
    std::string stage, reason;
    std::map<std::string, Category> keys;
    std::vector<ChunkReport> chunks;
    bool pending = false, cancelled = false, fault = false, authorized = false, any_reader = false;
    std::string render() const {
        std::ostringstream o;
        o << "stage=" << stage << " reason=" << reason << " ticket=" << identity.ticket
          << " epoch=" << identity.epoch << " generation=" << identity.generation_slot
          << " layer=" << context.layer << " rank=" << context.rank << " consumer=" << context.consumer
          << " row_base=" << row_base << " extent=" << extent
          << " pending=" << pending << " cancelled=" << cancelled << " fault=" << fault
          << " authorized=" << authorized << " any_reader=" << any_reader;
        for (const auto& c : chunks) {
            const auto& p = c.expected; const auto& a = c.observed;
            o << " [helper=" << p.helper << " lane=" << p.lane << " ring_slot=" << p.ring_slot
              << " index=" << p.index << " range=" << p.row_base << '+' << p.extent
              << " expected_sequence=" << p.sequence << " present=" << c.present
              << " observed_sequence=" << a.sequence << " observed_ticket=" << a.identity.ticket
              << " observed_epoch=" << a.identity.epoch << " observed_generation=" << a.identity.generation_slot
              << " expected_count=" << c.expected_count << " declared=" << a.declared_count
              << " claimed=" << c.claimed_count << " attempts=" << a.attempted
              << " done=" << a.done << " sealed=" << a.sealed << " overflow=" << a.overflow << ']';
        }
        for (const auto& kv : keys) {
            o << " " << kv.first << "_total=" << kv.second.total;
            for (const auto& v : kv.second.samples)
                o << " (" << v.key.token << ',' << v.key.slot << " expected_expert=" << v.expected_expert
                  << " observed_expert=" << v.observed_expert << " expected_bits=" << v.expected_bits
                  << " observed_bits=" << v.observed_bits << " observed_helper=" << v.observed_helper << ')';
        }
        return o.str();
    }
};
enum class Mode { chunk, final_union };
struct Lifecycle { bool live = true, cancelled = false, fault = false; };
struct Evaluation { Verdict verdict; Report report; bool refused = false; };
inline Evaluation evaluate(const Binding& binding, const std::vector<Chunk>& chunks,
                           Mode mode, Lifecycle life, size_t sample_limit) {
    Evaluation e;
    auto& v = e.verdict; auto& r = e.report;
    const auto& s = binding.sidecar();
    r.identity = s.identity; r.context = binding.context(); r.row_base = s.row_base; r.extent = s.extent;
    r.stage = mode == Mode::chunk ? "chunk-validation" : "final-union";
    v.cancelled = life.cancelled;
    auto reason = [&](const char* text) { if (r.reason.empty()) r.reason = text; };
    if (!binding.valid()) { v.invalid = true; r.stage = "input-validation"; reason("invalid-snapshot"); }
    if (life.fault) { v.invalid = true; reason("latched-fault"); }
    if (life.cancelled) reason("cancellation");
    auto add = [&](std::vector<Key>& field, const char* name, Key k, const Entry* expected, const Claim* observed) {
        if (std::find(field.begin(), field.end(), k) != field.end()) return;
        field.push_back(k);
        auto& cat = r.keys[name]; ++cat.total;
        if (cat.samples.size() < sample_limit)
            cat.samples.push_back({k, expected ? expected->expert : -1, observed ? observed->route.expert : -1,
                uint16_t(expected ? expected->weight_bits : 0), uint16_t(observed ? observed->route.weight_bits : 0),
                observed ? observed->helper : UINT32_MAX});
    };
    std::map<std::pair<uint32_t,uint32_t>, size_t> arrivals;
    std::map<uint32_t, std::set<Key>> helper_seen;
    if (binding.valid()) {
        if (mode == Mode::chunk && chunks.empty()) {
            if (life.live) v.pending = true;
            else { v.invalid = true; reason("completed-but-incomplete"); }
        }
        if (mode == Mode::chunk && chunks.size() > 1) { v.invalid = true; reason("invalid-chunk-scope"); }
        for (const auto& c : chunks) {
            const Plan* plan = nullptr;
            for (const auto& p : binding.plans()) if (p.helper == c.helper && p.index == c.index) plan = &p;
            if (++arrivals[{c.helper,c.index}] != 1) { v.stale = true; reason("replay"); }
            if (!plan) { v.invalid = true; reason("unexpected-claim"); }
            if (!same_identity(s.identity,c.identity) || !(binding.context() == c.context) ||
                (plan && (plan->sequence != c.sequence || plan->lane != c.lane || plan->ring_slot != c.ring_slot ||
                plan->row_base != c.row_base || plan->extent != c.extent))) {
                v.stale = true; reason("identity-mismatch");
            }
            std::map<Key, const Entry*> expected;
            if (plan) for (const auto& x : s.helpers[c.helper].routes)
                if (x.token >= plan->row_base && uint64_t(x.token) < uint64_t(plan->row_base) + plan->extent)
                    expected[key(x)] = &x;
            ChunkReport cr;
            cr.expected = plan ? *plan : Plan{c.helper,c.index,c.row_base,c.extent,c.lane,c.ring_slot,0};
            cr.observed = c; cr.observed.claims.clear(); cr.expected_count = expected.size();
            cr.claimed_count = c.claims.size(); cr.present = true; r.chunks.push_back(std::move(cr));
            bool waiting = !c.done && life.live && mode == Mode::chunk;
            if (!c.done) {
                if (waiting) v.pending = true;
                else { v.invalid = true; reason("completed-but-incomplete"); }
            }
            if (!c.sealed) {
                if (waiting) v.pending = true;
                else { v.invalid = true; reason("unsealed-log"); }
            }
            if (c.overflow || c.attempted != c.claims.size()) { v.invalid = true; reason("claim-log-overflow"); }
            const uint64_t capacity = plan ? uint64_t(plan->extent) * s.top_k : 0;
            if (c.declared_count > capacity || c.claims.size() > capacity || c.attempted > capacity) {
                v.invalid = true; reason("count-out-of-bounds");
            }
            const bool count_bad = c.declared_count != expected.size() || c.declared_count != c.claims.size();
            std::set<Key> seen;
            for (const auto& a : c.claims) {
                Key k = key(a.route);
                auto found = expected.find(k);
                const Entry* want = found == expected.end() ? nullptr : found->second;
                if (!seen.insert(k).second || !helper_seen[c.helper].insert(k).second) {
                    add(v.duplicate,"duplicate",k,want,&a); reason("duplicate-claim");
                }
                if (!want) { add(v.unexpected,"unexpected",k,nullptr,&a); reason("unexpected-claim"); }
                else {
                    if (a.helper != c.helper) { add(v.wrong_helper,"wrong-helper",k,want,&a); reason("wrong-helper"); }
                    if (a.route.expert != want->expert) { add(v.wrong_expert,"wrong-expert",k,want,&a); reason("wrong-expert"); }
                    if (a.route.weight_bits != want->weight_bits) { add(v.wrong_weight,"wrong-weight",k,want,&a); reason("wrong-weight-bits"); }
                }
                if (a.outcome != Outcome::accepted) { v.invalid = true; reason("claim-attempt-refused"); }
            }
            for (const auto& x : expected) if (!seen.count(x.first)) add(v.missing,"missing",x.first,x.second,nullptr);
            if (seen.size() < expected.size() && !waiting) reason("completed-but-incomplete");
            // Pending is allowed only for a matching live unfinished scope.
            if (count_bad && !waiting) { v.invalid = true; reason("count-disagreement"); }
        }
        if (mode == Mode::final_union) for (const auto& p : binding.plans()) {
            if (arrivals.count({p.helper,p.index})) continue;
            ChunkReport cr; cr.expected = p;
            for (const auto& x : s.helpers[p.helper].routes)
                if (x.token >= p.row_base && uint64_t(x.token) < uint64_t(p.row_base) + p.extent) {
                    ++cr.expected_count; add(v.missing,"missing",key(x),&x,nullptr);
                }
            r.chunks.push_back(cr); v.invalid = true; reason("completed-but-incomplete");
        }
    }
    const bool bad_keys = !v.duplicate.empty() || !v.unexpected.empty() || !v.wrong_helper.empty() ||
        !v.wrong_expert.empty() || !v.wrong_weight.empty();
    e.refused = v.invalid || v.stale || v.cancelled || bad_keys || (!v.pending && !v.missing.empty());
    if (e.refused) v.pending = false;
    r.pending = v.pending; r.cancelled = v.cancelled; r.fault = life.fault || e.refused;
    r.authorized = v.complete();
    if (r.reason.empty()) r.reason = v.pending ? "pending-while-live" : "complete";
    return e;
}

// Parent authority: freeze ALL pass bindings before any reader. Host-only,
// serial caller ownership. No reset/recovery API: retirement/quiescence and a
// newly admitted identity belong to the existing lifecycle. Failed evidence
// remains available even after a later successful-looking poll or another pass.
class Parent {
    const Identity identity_;
    const std::vector<Binding> passes_;
    bool fault_ = false, any_reader_ = false;
    std::vector<bool> final_;
    std::vector<std::set<std::pair<uint32_t,uint32_t>>> readers_;
    std::vector<Evaluation> failures_;
public:
    Parent(Identity identity, std::vector<Binding> passes)
        : identity_(identity), passes_(std::move(passes)), final_(passes_.size(), false), readers_(passes_.size()) {
        if (!identity_valid(identity_) || passes_.empty()) fault_ = true;
        uint64_t end = passes_.empty() ? 0 : passes_[0].sidecar().row_base;
        for (const auto& p : passes_) {
            if (!p.valid() || !same_identity(identity_,p.sidecar().identity) || p.sidecar().row_base != end) fault_ = true;
            end = uint64_t(p.sidecar().row_base) + p.sidecar().extent;
        }
    }
    Evaluation gate(size_t pass, const std::vector<Chunk>& chunks, Mode mode, Lifecycle life, size_t samples) {
        if (pass >= passes_.size()) {
            fault_ = true; Evaluation e; e.verdict.invalid = true; e.refused = true;
            e.report.identity = identity_; e.report.stage = "input-validation"; e.report.reason = "invalid-pass";
            e.report.fault = true; e.report.any_reader = any_reader_;
            if (failures_.empty()) failures_.push_back(e);
            return e;
        }
        life.fault = life.fault || fault_;
        auto e = evaluate(passes_[pass], chunks, mode, life, samples);
        if (final_[pass] && mode == Mode::chunk) {
            e.verdict.stale = true; e.verdict.pending = false; e.refused = true;
            e.report.reason = "replay"; e.report.authorized = false; e.report.pending = false; e.report.fault = true;
        }
        e.report.any_reader = any_reader_;
        if (e.refused) { fault_ = true; if (failures_.empty()) failures_.push_back(e); }
        if (e.verdict.complete()) {
            if (mode == Mode::final_union) {
                e.report.authorized = !final_[pass];
                final_[pass] = true;
            } else {
                e.report.authorized = readers_[pass].insert({chunks[0].helper,chunks[0].index}).second;
                any_reader_ = true;
            }
        }
        e.report.any_reader = any_reader_;
        return e;
    }
    bool failed() const { return fault_; }
    bool deliverable() const { return !fault_ && std::all_of(final_.begin(),final_.end(),[](bool x){ return x; }); }
    const std::vector<Evaluation>& failures() const { return failures_; }
};
}} // namespace r3::route_sidecar
