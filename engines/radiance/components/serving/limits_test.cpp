// RSC24: the limit table against Timing and the x-bigcherry decoder.
#include "session_limits.h"
#include "xbigcherry.h"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace bc::serving;
using std::chrono::seconds;
using Json = nlohmann::json;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

static Json config(Json limits) {
    return Json{{"schema", 1}, {"description", "t"}, {"ranks", Json::array({{{"arch", "gfx1100"}, {"count", 1}}})},
                {"limits", std::move(limits)}};
}

static bool refused(const Json& limits) {
    try { (void)decode_x_bigcherry(config(limits)); } catch (const std::invalid_argument&) { return true; }
    return false;
}

int main() {
    // every key of the table is accepted, sets its own field and no other, and is named by explain
    for (const Limit& limit : kLimits) {
        Timing timing;
        apply_limits(decode_x_bigcherry(config({{limit.key, 7}})).limits, timing);
        for (const Limit& other : kLimits)
            CHECK(timing.*other.field == (&other == &limit ? std::chrono::milliseconds(seconds(7)) : Timing{}.*other.field));
        CHECK(describe_limits({{limit.key, 7}}).find(std::string(limit.key) + " 7 (x-bigcherry.limits)") !=
              std::string::npos);
        for (const Json& bad : {Json(0), Json(-1), Json(1.5), Json("60"), Json(true)})
            CHECK(refused({{limit.key, bad}}));
    }
    CHECK(refused({{"poll-s", 1}}));

    // the totals follow the phases, and an override of one phase carries through
    Timing timing;
    CHECK(timing.measuring_total() == seconds(900));
    CHECK(timing.serving_total() == seconds(600 + 90));
    CHECK(timing.stop_total() == seconds(3 * 60));
    apply_limits({{"stop-grace-s", 180}, {"canary-s", 10}}, timing);
    CHECK(timing.serving_total() == seconds(600 + 10));
    CHECK(timing.stop_total() == seconds(540));
    CHECK(refused({{"helper-ready-s", 60}}));
    // ENG29: a layout may still say that helpers run inside the engine, and nothing else
    Json layout = config(Json::object());
    layout.erase("limits");
    layout["helper"] = {{"run", "engine"}, {"combine", true}};
    CHECK(decode_x_bigcherry(layout).helper == Json({{"combine", true}}));
    layout["helper"]["run"] = "process";
    bool no_choice = false;
    try { (void)decode_x_bigcherry(layout); } catch (const std::invalid_argument&) { no_choice = true; }
    CHECK(no_choice);
    std::puts("limits_test: ok");
    return 0;
}
