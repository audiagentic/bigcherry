#include "live_policy_ingest.h"
#include "calibration.h"
#include "live_policy.h"
#include "plan_cache.h"
#include <cassert>
#ifdef NDEBUG
#error "assert-based test built with NDEBUG: its assertions would not run"
#endif
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace fs = std::filesystem;
namespace sv = bc::serving;
using Json = nlohmann::json;

// The declared narrow scope every ingested record is stored under; a variant changes one declared field.
static const Json kScope = {{"policy_key_version", 3}, {"model", "test-model"},
                            {"engine_cards", Json::array()}, {"helper_cards", Json::array()}};
static const Json kUnder = {{"layout", "flashnext-4gpu"}, {"objective", "balanced"}, {"power_profile", "stock"},
                            {"histogram_period_s", 1}};
static Json scope_named(const std::string& model) { Json s = kScope; s["model"] = model; return s; }
static sv::LivePolicyProvenance provenance(const Json& scope) {
    return sv::LivePolicyProvenance{scope, std::string(64, '1'), std::string(64, '2'),
                                    "revision-test", "run-abc", std::string(64, '3'), kUnder};
}

static void log_line(const fs::path& path, const Json& row) {
    std::ofstream out(path);
    assert(out);
    out << "helper: started\nRHP16_CALIBRATION_JSON " << row.dump() << "\n";
}
static bool refused(const fs::path& log, const fs::path& cache,
                    const std::string& key, const std::string& layout,
                    const std::string& objective, const std::string& target) {
    try { sv::ingest_live_policy_record(log, cache, key, layout, objective, target, provenance(kScope)); }
    catch (const std::runtime_error&) { return true; }
    return false;
}
int main() {
    const fs::path dir = fs::temp_directory_path() / ("bc-rhp16-ingest-" + std::to_string(::getpid()));
    fs::create_directories(dir);
    const fs::path log = dir / "worker.log", cache = dir / "calibration.toml";
    const std::string key(64, 'a'), store_key = sv::policy_calibration_key(kScope);
    {   // `bc-serve calibrate` starts from a zero-byte store: the strict reader refuses it until the empty-store header is written, and a store with content is left alone.
        const fs::path fresh = dir / "fresh.toml";
        { std::ofstream(fresh).flush(); }
        bool refused = false;
        try { (void)sv::Calibration::standard(fresh); } catch (const std::exception&) { refused = true; }
        assert(refused);
        sv::seed_empty_calibration_store(fresh);
        assert(!sv::read_live_policy_record(fresh, key));   // no record
        (void)sv::Calibration::standard(fresh);              // and the strict reader accepts it now
        const std::string seeded = [&] { std::ifstream in(fresh); return std::string(std::istreambuf_iterator<char>(in), {}); }();
        assert(seeded == sv::kEmptyCalibrationStore);
        sv::seed_empty_calibration_store(fresh);            // a second call changes nothing
        assert((std::ifstream(fresh).peek(), fs::file_size(fresh) == seeded.size()));
        sv::seed_empty_calibration_store(dir / "absent.toml");   // an absent path is not created here
        assert(!fs::exists(dir / "absent.toml"));
    }
    // The exact policy-live-9 golden inputs: run them through the serializer,
    // reader and original derivation, not a second implementation.
    Json m = {
        {"txn_p50_ns",1770000000ull}, {"txn_p95_ns",2720000000ull},
        {"copy_bytes_per_s",160000000ull}, {"heat_gap_max_ns",5040000000ull},
        {"heat_watermarked",0},
        {"hot_set_k",5931}, {"marginal_error_ppm",23000},
        {"marginal_observations",3}, {"drift_half_life_observations",59000000},
        {"observation_rate_per_s",10000000},
        {"observations_per_heat_delta",10000000},
        {"tail_share_gain_ppm",45000}, {"tail_lane_service_ns_per_s",750000000},
        {"tail_lane_row_ns",22222222},
        {"lane_lost_ns",100000000}, {"effect_rows_per_s",64},
        {"effect_noise_max_ns",2500000},
        {"effect_row_noise_ns",1550000},
        {"effect_window_noise_ladder",Json::array({
            Json::array({uint64_t(8),uint64_t(80000)}),
            Json::array({uint64_t(16),uint64_t(40000)}),
            Json::array({uint64_t(32),uint64_t(16000)}),
            Json::array({uint64_t(64),uint64_t(10000)})})},
        {"abort_quiescent_ns",1500000000ull}
    };
    Json row = {{"plan_cache_key",key}, {"layout","flashnext-4gpu"},
                {"objective","balanced"}, {"seeded","2026-11-05"},
                {"evidence","policy-live-9 measured plus synthetic effect/lanes/drift"},
                {"measurements",m}, {"absent",Json::object()}};
    log_line(log, row);
    // The helper sees the typed v1 key, while production derives from the
    // RSC03 plan-store key. Ingestion maps only after source validation.
    sv::ingest_live_policy_record(log, cache, key, "flashnext-4gpu", "balanced", store_key, provenance(kScope));
    const auto rec = sv::read_live_policy_record(cache, store_key);
    assert(!sv::read_live_policy_record(cache, key));
    assert(rec && sv::live_policy_record_complete(*rec));
    assert(rec->calibration_inputs && *rec->calibration_inputs == kScope);
    // Production records bind their scope and preserve measured-plan/build provenance.
    const Json& scope = kScope;
    const std::string stable_key = sv::policy_calibration_key(scope);
    const fs::path stable_store = dir / "scoped.toml";
    sv::ingest_live_policy_record(log, stable_store, key, "flashnext-4gpu", "balanced", stable_key,
                                  provenance(scope));
    const auto scoped_record = sv::read_live_policy_record(stable_store, stable_key);
    assert(scoped_record && scoped_record->calibration_inputs && *scoped_record->calibration_inputs == scope);
    assert(scoped_record->source_plan_key == std::string(64,'1') &&
           scoped_record->source_engine_build == std::string(64,'2'));
    assert(scoped_record->record_schema_version == 2);
    assert(scoped_record->calibration_kind == "radiance.live_policy");
    assert(scoped_record->calibration_key_fields == sv::policy_calibration_key_fields());
    assert(scoped_record->source_revision == "revision-test" && scoped_record->run_id == "run-abc");
    assert(scoped_record->host_facts_digest == std::string(64,'3'));
    assert(rec->record_schema_version == 2);
    // Verbatim native 2026-11-19 store, including earlier hash-only entries.
    constexpr const char* prod_key =
        "c15852057f3e99622b2a56b47d6cb97e692b19b2c11132206b2effeacf5601e5";
    const auto production = sv::read_live_policy_record(BC_CALIBRATION_PRODUCTION_FIXTURE, prod_key);
    assert(production && production->record_schema_version == 2);
    assert(production->calibration_inputs &&
           sv::policy_calibration_key(*production->calibration_inputs) == prod_key);
    assert(sv::live_policy_record_complete(*production));
    assert(!production->source_revision.empty() && !production->run_id.empty() &&
           production->host_facts_digest.size() == 64);   // a native v1 record carries its run provenance
    assert(sv::policy_calibration_key(scope) == stable_key);
    assert(scoped_record->measured_under == kUnder);   // kept as provenance, outside the key
    auto changed_build = scope;
    changed_build["engine_build"] = std::string(64,'5');
    assert(sv::policy_calibration_key(scope) != sv::policy_calibration_key(changed_build));
    // The store's declared inputs are narrow: a build identity cannot become
    // a key field merely by being included in source evidence.
    bool wide_scope_refused = false;
    try {
        sv::ingest_live_policy_record(log, dir/"wide-key.toml", key, "flashnext-4gpu",
                                      "balanced", sv::policy_calibration_key(changed_build),
                                      sv::LivePolicyProvenance{changed_build, std::string(64,'1'),
                                               std::string(64,'2'), "revision-test", "run-abc",
                                               std::string(64,'3')});
    } catch (const std::runtime_error&) { wide_scope_refused = true; }
    assert(wide_scope_refused);
    bool mismatched_provenance_refused = false;
    try {
        sv::ingest_live_policy_record(log, dir / "wrong-scope.toml", key, "flashnext-4gpu",
                                      "balanced", std::string(64,'3'),
                                      sv::LivePolicyProvenance{scope, std::string(64,'1'), std::string(64,'2')});
    } catch (const std::runtime_error&) { mismatched_provenance_refused = true; }
    assert(mismatched_provenance_refused);
    // Calib12: effect-only quantities absent, but all planner inputs
    // survived JSON -> strict ingest -> TOML -> strict reader.
    auto structural=row;
    for (const char* name : {"effect_rows_per_s","effect_noise_max_ns",
                             "effect_row_noise_ns","effect_window_noise_ladder"}) {
        structural["measurements"].erase(name);
        structural["absent"][name]="tail large lane has no peer reference on this layout";
    }
    log_line(log,structural);
    const fs::path structural_store=dir/"structural-effect-off.toml";
    const Json structural_scope = scope_named("structural");
    const std::string structural_key = sv::policy_calibration_key(structural_scope);
    sv::ingest_live_policy_record(log,structural_store,key,
                                  "flashnext-4gpu","balanced",structural_key,provenance(structural_scope));
    const auto structural_read=sv::read_live_policy_record(structural_store,structural_key);
    assert(structural_read && sv::live_policy_record_complete(*structural_read));
    assert(structural_read->absent.at("effect_window_noise_ladder") ==
           "tail large lane has no peer reference on this layout");
    const auto structural_policy=sv::derive_live_policy(
        *structural_read,sv::Calibration::standard(structural_store),
        {"","flashnext-4gpu","balanced"},2500000,{1000000000,1000000000});
    assert(structural_policy.policy.at("effect_gate")==false);
    assert(structural_policy.policy.at("max_moves")==174);
    assert(structural_policy.provenance.at(
        "/spec/handoff/placement/live_policy/effect_gate").at("source")
        .get<std::string>().find("tail large lane has no peer reference")!=std::string::npos);
    log_line(log,row);
    // A previous-schema absolute share-change measurement must not be
    // silently imported or accepted as a future policy input.
    auto obsolete = row;
    obsolete["measurements"]["tail_share_noise_ppm"] = 224359;
    log_line(log,obsolete);
    assert(refused(log,dir/"obsolete-tail-noise.toml",key,
                   "flashnext-4gpu","balanced",store_key));
    log_line(log,row);
    assert(rec->measurements.at("effect_window_noise_ladder").size()==4);
    assert(rec->measurements.at("heat_watermarked") == 0);
    auto invalid_ladder=row;
    invalid_ladder["measurements"]["effect_window_noise_ladder"]=Json::array({
        Json::array({uint64_t(32),uint64_t(20000)}),
        Json::array({uint64_t(16),uint64_t(10000)}),
        Json::array({uint64_t(64),uint64_t(5000)})});
    log_line(log,invalid_ladder);
    assert(refused(log,dir/"bad-window-order.toml",key,"flashnext-4gpu","balanced",store_key));
    log_line(log,row);
    const auto d = sv::derive_live_policy(*rec, sv::Calibration::standard(cache),
                                          {"", "flashnext-4gpu", "balanced"},
                                          2500000, {1000000000,1000000000});
    assert(d.policy.at("cadence_ns") == 2720000000ull+
           d.policy.at("effect_min_quiet_windows").get<uint64_t>()*
           ((d.policy.at("effect_window_samples").get<uint64_t>()*1000000000ull+63)/64));
    assert(d.policy.at("max_moves") == 174);
    assert(d.policy.at("min_residency_ns") == 83555555556ull);
    assert(d.policy.at("accept_unwatermarked_heat") == true);
    row["measurements"]["heat_watermarked"] = 1;
    log_line(log,row);
    const fs::path watermarked_store = dir / "watermarked.toml";
    sv::ingest_live_policy_record(log,watermarked_store,key,"flashnext-4gpu","balanced",store_key,provenance(kScope));
    auto with_mark = sv::read_live_policy_record(watermarked_store,store_key);
    assert(with_mark && with_mark->measurements.at("heat_watermarked") == 1);
    assert(!sv::derive_live_policy(*with_mark,sv::Calibration::standard(watermarked_store),
            {"","flashnext-4gpu","balanced"},2500000,{1000000000,1000000000})
            .policy.at("accept_unwatermarked_heat").get<bool>());
    row["measurements"]["heat_watermarked"] = 2;
    log_line(log,row);
    assert(refused(log,dir/"bad-mark.toml",key,"flashnext-4gpu","balanced",store_key));
    row["measurements"]["heat_watermarked"] = 0;
    log_line(log,row);
    const std::string original = [&] { std::ifstream in(cache); return std::string(
        std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()); }();
    assert(refused(log,cache,key,"flashnext-4gpu","balanced","")); // no plan-store key: the helper key is never stored
    try {
        sv::ingest_live_policy_record(log,cache,key,"flashnext-4gpu","balanced",store_key,provenance(kScope));
        assert(false); // no duplicates at the production plan-store key
    } catch (const std::runtime_error&) { }
    assert(refused(log,cache,std::string(64,'b'),"flashnext-4gpu","balanced",store_key));
    assert(refused(log,cache,key,"other-layout","balanced",store_key));
    assert(refused(log,cache,key,"flashnext-4gpu","latency",store_key));
    assert([&] { std::ifstream in(cache); return std::string(
        std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()); }() == original);
    { std::ofstream out(log); out << "RHP16_CALIBRATION_JSON not-json\n"; }
    assert(refused(log,dir/"bad.toml",key,"flashnext-4gpu","balanced",store_key));
    // Missing a quantity is explicit, accepted and remains uncalibrated.
    row["plan_cache_key"] = std::string(64, 'c');
    row["measurements"].erase("copy_bytes_per_s");
    row["absent"]["copy_bytes_per_s"] = "no per-helper throughput hook";
    log_line(log, row);
    const fs::path partial_cache = dir / "partial.toml";
    const Json partial_scope = scope_named("partial");
    const std::string partial_key = sv::policy_calibration_key(partial_scope);
    sv::ingest_live_policy_record(log, partial_cache, std::string(64,'c'), "flashnext-4gpu", "balanced", partial_key,
                                  provenance(partial_scope));
    const auto partial = sv::read_live_policy_record(partial_cache, partial_key);
    assert(partial && !sv::live_policy_record_complete(*partial));
    assert(partial->absent.at("copy_bytes_per_s") == "no per-helper throughput hook");
    row["absent"].erase("copy_bytes_per_s");
    log_line(log, row);
    assert(refused(log,dir/"missing-reason.toml",std::string(64,'c'),"flashnext-4gpu","balanced",store_key));
    // Hash-only rows (no calibration_inputs) are a format this build does not read: the strict reader refuses the store
    // and calibration-prune removes exactly those rows, leaving the scoped one byte for byte.
    {
        const fs::path old_store = dir / "old-store.toml";
        fs::copy_file(BC_CALIBRATION_HASH_ONLY_FIXTURE, old_store);
        constexpr const char* prod_key = "c2a1aa0eabcb2968a42876e364e0ac18a072f8fe0e229c8aaea838de27c5de6b";
        bool read_refused = false;
        try { (void)sv::read_live_policy_record(old_store, prod_key); }
        catch (const std::runtime_error& e) {
            read_refused = std::string(e.what()).find("unsupported record format") != std::string::npos;
        }
        assert(read_refused);
        const std::string before = [&] { std::ifstream in(old_store); return std::string(
            std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()); }();
        const auto planned = sv::prune_live_policy_store(old_store, false);
        assert(planned.size() == 7);   // six hash-only rows and the pre-v1 scoped one
        assert([&] { std::ifstream in(old_store); return std::string(
            std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()); }() == before);  // dry run
        assert(sv::prune_live_policy_store(old_store, true) == planned);
        assert(!sv::read_live_policy_record(old_store, prod_key));   // every row was an unsupported format
        const std::string pruned = [&] { std::ifstream in(old_store); return std::string(
            std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()); }();
        assert(pruned.find("[[live_policy_record]]") == std::string::npos);
        // The supported store is left alone, byte for byte.
        {   // A migratable version 1 record is never dropped: with prunable rows beside it, --apply refuses and
            // leaves the file as it was.
            const fs::path mixed = dir / "mixed-store.toml";
            const auto slurp = [](const fs::path& p) { std::ifstream in(p); return std::string(
                std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()); };
            std::string v1 = slurp(BC_CALIBRATION_PRODUCTION_FIXTURE);
            v1.replace(v1.find("record_schema_version = 2"), 25, "record_schema_version = 1");
            const std::string hash_only = "[[live_policy_record]]\nplan_cache_key = \"" + std::string(64, 'e') + "\"\n";
            std::ofstream(mixed) << v1 << "\n" << hash_only;
            const std::string before_mixed = slurp(mixed);
            std::string refusal;
            try { (void)sv::prune_live_policy_store(mixed, true); }
            catch (const std::runtime_error& e) { refusal = e.what(); }
            assert(refusal.find("do not prune it") != std::string::npos && slurp(mixed) == before_mixed);
        }
        const fs::path good_store = dir / "good-store.toml";
        fs::copy_file(BC_CALIBRATION_PRODUCTION_FIXTURE, good_store);
        assert(sv::prune_live_policy_store(good_store, true).empty());
        const bool unchanged = [&] {
            std::ifstream a(good_store), b(BC_CALIBRATION_PRODUCTION_FIXTURE);
            return std::string(std::istreambuf_iterator<char>(a), std::istreambuf_iterator<char>()) ==
                   std::string(std::istreambuf_iterator<char>(b), std::istreambuf_iterator<char>());
        }();
        assert(unchanged);
        assert(sv::prune_live_policy_store(old_store, true).empty());   // idempotent
    }
    fs::remove_all(dir);
}
