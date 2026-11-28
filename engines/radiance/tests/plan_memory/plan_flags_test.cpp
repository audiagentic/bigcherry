// Card-free test of rad0011's plan mode and start-up check (core/bc_plan_check.cpp): --plan-memory FILE, the check armed
// with an expected plan and floor (from a measured manifest in the engine; from the admission vectors here), and the one
// start-up line. The manifest-to-check path through main()'s real call order is manifest_main_order_test.cpp. Built and run by tools/tests/patch/test_radiance_patch_packages.py with the admission
// vectors and a scratch directory as arguments. Prints "ok" on success.
#include "bc_plan_check.h"

#include "admission.h"
#include "serving_codec.h"
#include "strict_json.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

// rad0011 reads the owner admission's expected plan (rad0070 core/bc_serving_engine.cpp, linked here); it asks the engine's
// option table for its names, which this test never uses.
namespace rad::diag {
std::vector<std::string> config_option_names() { return {}; }
}  // namespace rad::diag

namespace {
namespace v2 = bc::serving::v2;
using Json = nlohmann::json;
int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++failures;
    }
}

/* Runs fn with stderr redirected to a file and returns what it wrote. */
std::string captured(const std::string& scratch, const std::function<void()>& fn) {
    const std::string file = scratch + "/stderr.txt";
    std::fflush(stderr);
    std::freopen(file.c_str(), "w", stderr);
    fn();
    std::fflush(stderr);
    std::ifstream in(file);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

int take(const std::string& scratch, std::vector<std::string> args, std::string* err, std::vector<std::string>* left = nullptr) {
    std::vector<char*> argv = {const_cast<char*>("radiance")};
    for (std::string& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    int argc = static_cast<int>(argv.size()) - 1;
    char** av = argv.data();
    int rc = -1;
    *err = captured(scratch, [&] { rc = bc_plan::take_flags(&argc, &av); });
    if (left) {
        left->clear();
        for (int i = 1; i < argc; ++i) left->push_back(av[i]);
    }
    return rc;
}

void write(const std::string& path, const std::string& text) {
    std::ofstream(path, std::ios::binary | std::ios::trunc) << text;
}

/* RSC17: one rank's usable VRAM from the native budget's costs and reserve rules. */
constexpr int64_t MiB = int64_t(1) << 20;

bc_plan::RankRoom rank(const char* bdf) {
    bc_plan::RankRoom r;
    r.bdf = bdf;
    r.free = 10000 * MiB;
    r.drift = 16 * MiB;
    r.headroom = 96 * MiB;
    r.arena = 1000 * MiB;
    r.staging = 100 * MiB;
    r.n_queues = 4;
    r.queue_bytes = 8 * MiB;
    r.queue_scratch = 160 * MiB;
    r.prefetch = 18 * MiB;
    r.statics = 500 * MiB;
    r.weights_mib = 3000;
    r.kv_mib = 5578; /* 1000 + 100 + 32 + 160 + 18 + 3000 + 5578 = 9888 = 10000 - 16 - 96 */
    return r;
}

bc_plan::RankLedger ledger_of(const bc_plan::RankRoom& r) {
    bc_plan::RankLedger l;
    check(bc_plan::rank_ledger(r, &l), "a complete rank has a ledger: " + r.bdf);
    return l;
}

void test_rank_ledger() {
    const bc_plan::RankRoom base = rank("0000:03:00.0");
    bc_plan::RankLedger l = ledger_of(base);
    check(l.required == 9888 * MiB && l.fixed == (1000 + 100 + 32 + 160 + 18 + 500) * MiB && l.reserve == 96 * MiB &&
              l.usable == 9888 * MiB && l.margin == 0,
          "a split that fills the card leaves a margin of exactly 0: " + std::to_string(l.margin));

    /* MiB boundaries: one more MiB of either pool is one MiB short; one byte less free is one byte short. */
    bc_plan::RankRoom r = base;
    r.kv_mib += 1;
    check(ledger_of(r).margin == -MiB, "one MiB of KV past the room");
    r = base;
    r.weights_mib -= 1;
    check(ledger_of(r).margin == MiB, "one MiB of weights back");
    r = base;
    r.free -= 1;
    check(ledger_of(r).margin == -1, "the margin is in bytes, never rounded to MiB");

    /* Queue scratch and prefetch are each charged once, in both figures. */
    r = base;
    r.queue_scratch = 0;
    check(ledger_of(r).required == l.required - 160 * MiB && ledger_of(r).fixed == l.fixed - 160 * MiB &&
              ledger_of(r).margin == 160 * MiB, "queue scratch is a cost of its own");
    r = base;
    r.prefetch = 0;
    check(ledger_of(r).required == l.required - 18 * MiB && ledger_of(r).fixed == l.fixed - 18 * MiB,
          "the prefetch ring is a cost of its own");
    r = base;
    r.stage = 5 * MiB;
    r.host_pinned = 7 * MiB;
    check(ledger_of(r).required == l.required + 12 * MiB, "prefill stage and unified host pool are charged");

    /* Reserve rules: the larger of headroom and the host's share; drift always; the held-out allocation comes back from
     * the reserve, but the engine is never given more than is free; a fleet's grant stands for the card, no headroom. */
    r = base;
    r.host_reserve = 200 * MiB;
    check(ledger_of(r).reserve == 200 * MiB && ledger_of(r).margin == -104 * MiB, "the host's share is the larger reserve");
    r.host_reserve = 50 * MiB;
    check(ledger_of(r).reserve == 96 * MiB, "headroom is the larger reserve");
    r = base;
    r.held_out = 40 * MiB;
    check(ledger_of(r).usable == l.usable + 40 * MiB, "the held-out allocation comes back");
    r.held_out = 4000 * MiB;
    check(ledger_of(r).usable == r.free, "usable is never above what is free");
    r = base;
    r.claim = 9000 * MiB;
    check(ledger_of(r).reserve == 0 && ledger_of(r).usable == 8984 * MiB, "a fleet grant, less the drift");
    r.claim = 20000 * MiB;
    check(ledger_of(r).usable == r.free, "a grant above free is not backed");

    /* A stored Flash-Next start (one R9700). Its record had required 33650104840 and fixed 8449038856 bytes with neither
     * the 160 MiB queue scratch nor the 18 MiB prefetch ring, 290.8 MiB below free; its budget log left 96.76 MiB
     * unclaimed with 96 MiB of headroom. With both, under 1 MiB is usable beyond the reserve. The split between statics
     * and the other fixed terms is not in the log, so the record's two sums are reproduced with statics as the rest. */
    r = rank("0000:09:00.0");
    r.free = 33954988032;
    r.weights_mib = 8305;
    r.kv_mib = 21270;
    const int64_t recorded_beside = 33650104840 - (r.weights_mib + r.kv_mib) * MiB;
    r.arena = recorded_beside - r.n_queues * r.queue_bytes;
    r.staging = 0;
    r.statics = 8449038856 - recorded_beside;
    l = ledger_of(r);
    check(l.required == 33650104840 + 178 * MiB && l.fixed == 8449038856 + 178 * MiB && l.usable == r.free - 112 * MiB &&
              l.margin > 0 && l.margin < MiB,
          "the stored start's usable margin: " + std::to_string(l.margin));

    /* Refusals: negative and oversized inputs, nothing required, static weights past the weights pool. */
    bc_plan::RankLedger unused;
    r = base;
    r.queue_scratch = -1;
    check(!bc_plan::rank_ledger(r, &unused), "a negative cost is refused");
    r = base;
    r.arena = 9007199254740991LL;
    check(!bc_plan::rank_ledger(r, &unused), "a sum past the I-JSON range is refused");
    r = base;
    r.kv_mib = INT64_MAX / 2;
    check(!bc_plan::rank_ledger(r, &unused), "an oversized pool is refused");
    r = {};
    check(!bc_plan::rank_ledger(r, &unused), "a rank that requires nothing is refused");
    r = base;
    r.statics = (r.weights_mib + r.kv_mib + 1) * MiB;
    check(!bc_plan::rank_ledger(r, &unused), "fixed above required is refused");

    /* Unequal ranks, in either order: the limiting card is named by margin, not by free memory or position. */
    bc_plan::RankRoom big = rank("0000:09:00.0"), small = rank("0000:03:00.0");
    big.free = 32000 * MiB;
    big.kv_mib += 22000 - 5;   /* margin 5 MiB */
    small.kv_mib -= 50;        /* margin 50 MiB, on the smaller card */
    for (const std::vector<bc_plan::RankRoom>& order : {std::vector<bc_plan::RankRoom>{small, big},
                                                        std::vector<bc_plan::RankRoom>{big, small}}) {
        const std::vector<bc_plan::RankLedger> ls = {ledger_of(order[0]), ledger_of(order[1])};
        const size_t at = bc_plan::limiting_rank(order, ls);
        check(order[at].bdf == big.bdf && ls[at].margin == 5 * MiB, "the least margin limits: " + order[at].bdf);
        const std::string report = bc_plan::rank_ledger_report(order, ls);
        check(report.find("limiting rank " + std::to_string(at) + " 0000:09:00.0: usable margin 5.00 MiB (5242880 bytes)") !=
                  std::string::npos &&
                  report.find("0000:03:00.0: free 10000.00 MiB") != std::string::npos &&
                  report.find("queue scratch 160.00 + prefetch 18.00") != std::string::npos &&
                  std::count(report.begin(), report.end(), '\n') == 3,
              "one line per rank and the limiting one: " + report);
    }
    /* Equal margins: the same card in either order. */
    const bc_plan::RankRoom a = rank("0000:03:00.0"), b = rank("0000:06:00.0");
    for (const std::vector<bc_plan::RankRoom>& order :
         {std::vector<bc_plan::RankRoom>{a, b}, std::vector<bc_plan::RankRoom>{b, a}}) {
        const std::vector<bc_plan::RankLedger> ls = {ledger_of(order[0]), ledger_of(order[1])};
        check(order[bc_plan::limiting_rank(order, ls)].bdf == a.bdf, "a tie names the lower address");
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::printf("usage: plan_flags_test <admission-vectors.json> <scratch dir>\n");
        return 2;
    }
    const std::string scratch = argv[2];
    std::ifstream vin(argv[1]);
    const Json vectors = Json::parse(vin);
    const Json* prod = nullptr;
    for (const Json& v : vectors.at("vectors"))
        if (v.at("name") == "prod-a3-reading-1") prod = &v;
    if (!prod) {
        std::printf("FAIL: no prod-a3-reading-1 vector\n");
        return 1;
    }
    const std::string expected_file = scratch + "/expected.plan.json";   // only to show the retired flag is not taken
    write(expected_file, prod->at("expected").dump());
    const std::string ppm = "600000";
    std::string err;
    std::vector<std::string> left;
    int rc0 = -1;

    // no flags: nothing is taken, nothing changes
    check(take(scratch, {"--model", "m.rad", "--port", "8080"}, &err, &left) == 0 && bc_plan::mode() == bc_plan::Mode::none &&
              left == std::vector<std::string>({"--model", "m.rad", "--port", "8080"}) && err.empty(),
          "no plan flags: argv untouched, mode none");

    // --plan-memory FILE is taken off argv
    check(take(scratch, {"--model", "m.rad", "--plan-memory", "/tmp/out.json", "--port", "1"}, &err, &left) == 0 &&
              bc_plan::mode() == bc_plan::Mode::measure && bc_plan::measure_out() == "/tmp/out.json" &&
              left == std::vector<std::string>({"--model", "m.rad", "--port", "1"}),
          "--plan-memory takes its FILE and leaves the rest");
    check(take(scratch, {"--plan-memory"}, &err) == 2 && err.find("BC_CFG_INVALID_VALUE") != std::string::npos &&
              err.find("needs a value") != std::string::npos, "--plan-memory without a file is a usage error: " + err);

    // --plan-memory twice is a usage error; there is no flag that supplies an expected plan
    check(take(scratch, {"--plan-memory", "/tmp/a.json", "--plan-memory", "/tmp/b.json"}, &err) == 2 &&
              err.find("given twice") != std::string::npos, "a repeated --plan-memory is a usage error: " + err);
    check(take(scratch, {"--plan-check", expected_file, "--plan-check-floor-ppm", ppm}, &err, &left) == 0 &&
              bc_plan::mode() == bc_plan::Mode::none &&
              left == std::vector<std::string>({"--plan-check", expected_file, "--plan-check-floor-ppm", ppm}),
          "the retired --plan-check flags are not taken: they stay on argv for radiance to refuse as unknown options");

    // the floor is range-checked by the shared validator when the check is armed
    v2::EnginePlan expected_plan;
    check(!v2::decode(prod->at("expected"), "", &expected_plan), "the vector's expected plan decodes");
    for (int64_t bad : {int64_t(-1), int64_t(1000000), int64_t(5000000)}) {
        err = captured(scratch, [&] { rc0 = bc_plan::arm(expected_plan, bad); });
        check(rc0 == 2 && err.find("kv_backing_floor_ppm must be in [0, 1000000)") != std::string::npos &&
                  bc_plan::mode() != bc_plan::Mode::check,
              "floor " + std::to_string(bad) + " is refused and arms nothing: rc " + std::to_string(rc0) + " " + err);
    }
    check(bc_plan::arm(expected_plan, 999999) == 0 && bc_plan::mode() == bc_plan::Mode::check, "floor 999999 is in range");
    check(bc_plan::arm(expected_plan, 0) == 0, "floor 0 is in range");

    // the check: admitted prints one line with its margins; a refusal is the shared error with its exit code
    check(bc_plan::arm(expected_plan, 600000) == 0 && bc_plan::mode() == bc_plan::Mode::check, "a valid check is armed");
    v2::EnginePlan live;
    check(!v2::decode(prod->at("live"), "", &live), "the vector's live plan decodes");
    int rc = -1;
    err = captured(scratch, [&] { rc = bc_plan::check(live); });
    check(rc == 0 && err.find("plan check: admitted") != std::string::npos && err.find("margin") != std::string::npos &&
              std::count(err.begin(), err.end(), '\n') == 1,
          "an admitted plan prints one line with margins: " + err);

    v2::EnginePlan short_kv = live;
    short_kv.vram.kv_resolved = 1;   // far below kv_required
    err = captured(scratch, [&] { rc = bc_plan::check(short_kv); });
    check(rc == 4 && err.find("radiance: config: BC_CFG_ADMISSION_REFUSED (RAD_E_NOMEM, -6)") != std::string::npos &&
              err.find("admission: resolved KV") != std::string::npos && err.find("kv_required") != std::string::npos,
          "a short resolved KV is refused, exit 4, naming kv_required: " + err);

    v2::EnginePlan drifted = live;
    drifted.vram.statics += 1;   // a stable fact that moved
    err = captured(scratch, [&] { rc = bc_plan::check(drifted); });
    check(rc == 2 && err.find("BC_CFG_PLAN_MISMATCH") != std::string::npos && err.find("VRAM statics") != std::string::npos,
          "a drifted stable fact is a plan mismatch, exit 2: " + err);

    // one byte of drift in a host consumer is refused too
    v2::EnginePlan host_drift = live;
    host_drift.host[0].bytes += 1;
    err = captured(scratch, [&] { rc = bc_plan::check(host_drift); });
    check(rc == 2 && err.find("BC_CFG_PLAN_MISMATCH") != std::string::npos, "one byte of host drift is refused: " + err);

    // The same difference on a host that cannot hold the planned pinned consumers is a room refusal (typed exit 4, needed and
    // available named), not drift: memory moved between the owner's admission and the engine's placement.
    {
        v2::EnginePlan planned = expected_plan;
        planned.host[0].bytes = int64_t{1} << 50;   // far more than this host has
        planned.host[0].residence = v2::Residence::kPinned;
        check(bc_plan::arm(planned, 600000) == 0, "an expected plan with an enormous pinned consumer arms");
        v2::EnginePlan placed_elsewhere = live;
        placed_elsewhere.host[0].bytes = 0;   // the live plan placed it elsewhere: it differs from the planned one
        err = captured(scratch, [&] { rc = bc_plan::check(placed_elsewhere); });
        check(rc == 4 && err.find("BC_CFG_ADMISSION_REFUSED") != std::string::npos && err.find("BC_CFG_PLAN_MISMATCH") == std::string::npos,
              "a mismatch the host cannot hold is a room refusal, exit 4: " + err);
        check(bc_plan::arm(expected_plan, 600000) == 0, "the vector's plan is armed again");
    }

    // Every normative admission vector through the engine's own entry points: the expected plan decoded as the manifest
    // reader decodes it, bc_plan::arm (the floor), then bc_plan::check. The exit code and the message must be what the vector
    // says (admit 0, admission 4, plan or input 2).
    {
        // Where each vector meets production code: 54 reach bc_plan::check; the rest are refused earlier, at the strict decode
        // of the expected plan or the floor range (3), or are a live plan the contract cannot even decode (1: the engine builds
        // its live plan in process, as a typed struct, so a missing field there is a decode failure of the vector).
        int ran = 0, through_check = 0, refused_at_flags = 0, live_undecodable = 0;
        for (const Json& v : vectors.at("vectors")) {
            const std::string name = v.at("name").get<std::string>(), cls = v.at("verdict").value("class", std::string("admit"));
            const bool admit = v.at("verdict").at("admit").get<bool>();
            const int want_exit = admit ? 0 : cls == "admission" ? 4 : 2;
            const std::string needle = admit ? std::string() : v.at("verdict").at("needle").get<std::string>();
            ++ran;
            const int64_t vppm = v.at("ppm").get<int64_t>();
            v2::EnginePlan expected, live_plan;
            // the strict reader first (it is what refuses a byte count past I-JSON's 2^53 - 1), then the generated decode
            v2::Result<Json> strict = v2::parse_strict_json(v.at("expected").dump(), "vec-expected.json");
            v2::Status decoded = strict ? v2::decode(strict.value(), "", &expected) : v2::Status{};
            int rc = 0;
            err = captured(scratch, [&] {
                if (!strict) {
                    std::fputs(v2::render_human("radiance", strict.error()).c_str(), stderr);
                    rc = v2::exit_code_of(strict.error());
                } else if (decoded) {
                    std::fputs(v2::render_human("radiance", *decoded).c_str(), stderr);
                    rc = v2::exit_code_of(*decoded);
                } else {
                    rc = bc_plan::arm(expected, vppm);
                }
            });
            const bool live_ok = !v2::decode(v.at("live"), "", &live_plan);
            if (rc != 0) {
                ++refused_at_flags;
                check(!admit && cls == "input" && rc == 2, "vector " + name + ": refused before the check with exit 2, got " + std::to_string(rc) + " " + err);
                if (vppm < 0 || vppm >= 1000000)
                    check(err.find("kv_backing_floor_ppm must be in [0, 1000000)") != std::string::npos && err.find("BC_CFG_INVALID_VALUE") != std::string::npos,
                          "vector " + name + ": the floor refusal names the range: " + err);
                else
                    check(err.find("BC_CFG_INVALID_FORMAT") != std::string::npos && err.find("vram.kv_ceiling") != std::string::npos &&
                              err.find("outside I-JSON's +/-(2^53 - 1)") != std::string::npos && err.find("vec-expected.json") != std::string::npos,
                          "vector " + name + ": the expected-plan refusal is invalid_format at vram.kv_ceiling naming the file: " + err);
                continue;
            }
            check(bc_plan::mode() == bc_plan::Mode::check, "vector " + name + ": the check is armed");
            if (!live_ok) {
                ++live_undecodable;
                const auto e = v2::decode(v.at("live"), "live", &live_plan);
                check(!admit && cls == "input" && e && e->code == (name == "kv-resolved-missing" ? v2::ConfigErrorCode::missing_field
                                                                                                   : v2::ConfigErrorCode::invalid_value),
                      "vector " + name + ": the live plan fails decoding with the vector's code");
                continue;
            }
            ++through_check;
            err = captured(scratch, [&] { rc = bc_plan::check(live_plan); });
            check(rc == want_exit, "vector " + name + ": exit " + std::to_string(want_exit) + ", got " + std::to_string(rc) + " " + err);
            if (!admit)
                check(err.find(needle) != std::string::npos, "vector " + name + ": message names '" + needle + "': " + err);
            else
                check(err.find("plan check: admitted") != std::string::npos, "vector " + name + ": admitted line: " + err);
        }
        check(ran >= 46 && through_check + refused_at_flags + live_undecodable == ran, "every vector met production code");
        check(through_check == 54 && refused_at_flags == 3 && live_undecodable == 1,
              "54 through bc_plan::check, 3 refused before it, 1 undecodable live plan (got " + std::to_string(through_check) + "/" +
                  std::to_string(refused_at_flags) + "/" + std::to_string(live_undecodable) + ")");
    }

    std::fclose(stderr);
    test_rank_ledger();

    if (failures) return 1;
    std::printf("ok\n");
    return 0;
}
